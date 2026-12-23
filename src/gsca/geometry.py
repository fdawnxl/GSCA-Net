import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import ConvexHull, QhullError

MIN_FACE_AREA = 1e-10


def fibonacci_directions(count: int) -> torch.Tensor:
    index = torch.arange(count, dtype=torch.float64)
    z = 1.0 - 2.0 * (index + 0.5) / count
    radius = torch.sqrt(1.0 - z * z)
    theta = math.pi * (3.0 - math.sqrt(5.0)) * index
    return torch.stack([radius * torch.cos(theta), radius * torch.sin(theta), z], dim=-1).float()


def quat_to_matrix(quats: torch.Tensor) -> torch.Tensor:
    w, x, y, z = F.normalize(quats, dim=-1).unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).unflatten(-1, (3, 3))


def upper_triangle(matrix: torch.Tensor) -> torch.Tensor:
    rows, cols = torch.triu_indices(3, 3, device=matrix.device)
    return matrix[..., rows, cols]


def gather(values: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    batch = torch.arange(len(values), device=values.device).view(-1, *([1] * (index.dim() - 1)))
    return values[batch, index]


def hull_planes(vertices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Outward unit normals [B,K,F,3] and offsets [B,K,F] of the convex hulls of vertices [B,K,V,3].

    Qhull only selects the face topology; the planes are recomputed from the vertices, so they are exact and
    differentiable almost everywhere. Unused and sliver faces get a -inf offset and never win the maximum.
    """
    batch, hulls, count = vertices.shape[:3]
    points = vertices.detach().double().cpu().numpy().reshape(-1, count, 3)
    faces = np.zeros((len(points), 2 * count - 4, 3), dtype=np.int64)
    used = np.zeros(faces.shape[:2], dtype=bool)
    for number, cloud in enumerate(points):
        try:
            hull = ConvexHull(cloud)
        except QhullError:
            hull = ConvexHull(cloud, qhull_options="QJ")
        simplices = hull.simplices.copy()
        corners = cloud[simplices]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        flipped = np.einsum("ij,ij->i", normals, hull.equations[:, :3]) < 0
        simplices[flipped] = simplices[flipped][:, ::-1]
        faces[number, : len(simplices)] = simplices
        used[number, : len(simplices)] = np.linalg.norm(normals, axis=1) > MIN_FACE_AREA
    index = torch.from_numpy(faces).to(vertices.device)
    corners = gather(vertices.flatten(0, 1), index)
    mask = torch.from_numpy(used).to(vertices.device)
    placeholder = torch.eye(3, device=vertices.device)[:2]
    edges = torch.where(mask[..., None, None], corners[..., 1:, :] - corners[..., :1, :], placeholder)
    normals = F.normalize(torch.linalg.cross(edges[..., 0, :], edges[..., 1, :]), dim=-1, eps=MIN_FACE_AREA)
    offsets = -(normals * corners[..., 0, :]).sum(-1)
    offsets = offsets.masked_fill(~mask, float("-inf"))
    return normals.unflatten(0, (batch, hulls)), offsets.unflatten(0, (batch, hulls))


def hull_distance(planes: tuple[torch.Tensor, torch.Tensor], points: torch.Tensor) -> torch.Tensor:
    """Largest face-plane distance [B,K,Q] of points [B,Q,3]: exact inside (negative), a lower bound outside."""
    normals, offsets = planes
    return (torch.einsum("bqc,bkfc->bkqf", points, normals) + offsets[:, :, None]).amax(dim=-1)


def union_occupancy(distance: torch.Tensor, existence: torch.Tensor, sharpness: float) -> torch.Tensor:
    inside = existence[..., None] * torch.sigmoid(-sharpness * distance)
    return 1.0 - torch.exp(torch.log1p(-inside.clamp(max=1.0 - 1e-6)).sum(dim=1))


def union_distance(distance: torch.Tensor, existence: torch.Tensor) -> torch.Tensor:
    return (distance + 2.0 * (1.0 - existence[..., None])).amin(dim=1)
