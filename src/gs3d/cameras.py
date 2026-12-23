import math

import numpy as np

CAMERA_RADIUS = 2.0
CAMERA_FOV_DEG = 60.0
# canonical models are y up
UP_AXIS = 1


def make_cameras(
    n_views: int, width: int, min_elevation_deg: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Cameras spread evenly over the sphere, or over the part of it at least min_elevation_deg above the horizon."""
    if min_elevation_deg is None:
        return _sphere_cameras(n_views, width)
    limit = math.sin(math.radians(min_elevation_deg))
    total = math.floor(2 * n_views / (1.0 - limit))
    while True:
        viewmats, Ks = _sphere_cameras(total, width)
        up = -np.einsum("vij,vi->vj", viewmats[:, :3, :3], viewmats[:, :3, 3])[:, UP_AXIS] / CAMERA_RADIUS
        above = np.flatnonzero(up >= limit)
        if len(above) >= n_views:
            picked = above[np.linspace(0, len(above) - 1, n_views).round().astype(int)]
            return viewmats[picked], Ks[picked]
        total += 1


def _sphere_cameras(n_views: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    indices = np.arange(n_views, dtype=np.float64)
    golden = math.pi * (3.0 - math.sqrt(5.0))
    z = 1.0 - 2.0 * (indices + 0.5) / n_views
    r = np.sqrt(np.clip(1.0 - z * z, 0.0, 1.0))
    theta = golden * indices
    eyes = np.stack([r * np.cos(theta), r * np.sin(theta), z], axis=1) * CAMERA_RADIUS

    viewmats = np.zeros((n_views, 4, 4), dtype=np.float64)
    up_candidates = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    for i, eye in enumerate(eyes):
        forward = -eye / np.linalg.norm(eye)
        up = up_candidates[0]
        if abs(forward @ up) > 0.95:
            up = up_candidates[1]
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        c2w = np.eye(4)
        c2w[:3, 0] = right
        c2w[:3, 1] = down
        c2w[:3, 2] = forward
        c2w[:3, 3] = eye
        viewmats[i] = np.linalg.inv(c2w)
    Ks = np.broadcast_to(intrinsics(width), (n_views, 3, 3)).copy()
    return viewmats, Ks


def intrinsics(width: int) -> np.ndarray:
    focal = width / (2.0 * math.tan(math.radians(CAMERA_FOV_DEG) / 2.0))
    return np.array(
        [[focal, 0.0, width / 2.0], [0.0, focal, width / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def perspective(width: int, near: float = 0.01, far: float = 20.0) -> np.ndarray:
    """OpenGL clip-space projection for the camera described by intrinsics."""
    focal = intrinsics(width)[0, 0]
    projection = np.zeros((4, 4))
    projection[0, 0] = projection[1, 1] = focal / (width / 2.0)
    projection[2, 2] = (far + near) / (near - far)
    projection[2, 3] = 2.0 * far * near / (near - far)
    projection[3, 2] = -1.0
    return projection
