"""Outer-shell ground truth derived from visibility.

A point is free space when several cameras see it and solid otherwise; asking for several stops single rays that
slip through a crack in the mesh from cutting slits into the solid. Closed drawers and other hidden
interiors therefore count as solid, while cups and open shelves stay hollow, without needing watertight meshes.
"""

import re
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from scipy.spatial import cKDTree

from gs3d.cameras import intrinsics, make_cameras
from gs3d.render import render_depths

PART_TAG = re.compile(r"part(\d+)_")
UNKNOWN_PART = -1
NEAR_OVERSAMPLING = 4
DEVICE = "cuda"


@dataclass(frozen=True)
class ShellConfig:
    n_views: int = 500
    min_views: int = 3
    depth_width: int = 1600
    query_points: int = 200000
    surface_points: int = 50000
    surface_candidates: int = 150000
    uniform_fraction: float = 0.5
    query_padding: float = 0.05
    near_sigmas: tuple[float, float] = (0.005, 0.02)
    sheet_half_thickness: float = 0.002
    surface_offset: float = 0.004
    thin_limit: float = 0.03
    max_thickness: float = 0.1
    thickness_steps: int = 24


@torch.no_grad()
def visible_points(meshes: list[trimesh.Trimesh], points: np.ndarray, config: ShellConfig) -> np.ndarray:
    width = config.depth_width
    viewmats, _ = make_cameras(config.n_views, width)
    focal = float(intrinsics(width)[0, 0])
    seen = torch.zeros(len(points), dtype=torch.bool, device=DEVICE)
    hits = torch.zeros(len(points), dtype=torch.int16, device=DEVICE)
    remaining = torch.arange(len(points), device=DEVICE)
    positions = torch.from_numpy(points.astype(np.float32)).to(DEVICE)
    for viewmat, depth in zip(viewmats, render_depths(meshes, viewmats, width)):
        # the nearest depth around a pixel keeps rays that graze a silhouette from carving into the solid
        nearest = -F.max_pool2d(-torch.from_numpy(depth).to(DEVICE)[None, None], 3, stride=1, padding=1)[0, 0]
        matrix = torch.from_numpy(viewmat.astype(np.float32)).to(DEVICE)
        local = positions @ matrix[:3, :3].T + matrix[:3, 3]
        pixels = (local[:, :2] / local[:, 2:] * focal + width / 2.0).long()
        inside = ((pixels >= 0) & (pixels < width)).all(dim=1)
        pixels = pixels.clamp(0, width - 1)
        hit = inside & (local[:, 2] < nearest[pixels[:, 1], pixels[:, 0]])
        hits[hit] += 1
        done = hits >= config.min_views
        seen[remaining[done]] = True
        remaining, positions, hits = remaining[~done], positions[~done], hits[~done]
    return seen.cpu().numpy()


def _sample(
    meshes: list[trimesh.Trimesh], count: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    triangles = np.concatenate([m.triangles for m in meshes])
    owner = np.repeat(np.arange(len(meshes)), [len(m.faces) for m in meshes])
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    area = np.linalg.norm(cross, axis=1)
    cumulative = np.cumsum(area)
    face = np.minimum(np.searchsorted(cumulative, rng.random(count) * cumulative[-1], side="right"), len(area) - 1)
    u, v = rng.random((2, count, 1))
    flip = u + v > 1
    u, v = np.where(flip, 1 - u, u), np.where(flip, 1 - v, v)
    corners = triangles[face]
    points = corners[:, 0] + u * (corners[:, 1] - corners[:, 0]) + v * (corners[:, 2] - corners[:, 0])
    return points, cross[face] / np.maximum(area[face, None], 1e-20), owner[face]


def mesh_part(mesh: trimesh.Trimesh) -> int:
    """Index of the source file the importer merged this mesh from."""
    match = PART_TAG.match(getattr(getattr(mesh.visual, "material", None), "name", None) or "")
    return int(match.group(1)) if match else UNKNOWN_PART


def build_shell(meshes: list[trimesh.Trimesh], config: ShellConfig, seed: int = 0) -> dict[str, np.ndarray]:
    """Collider targets for meshes that are already in the canonical frame."""
    rng = np.random.default_rng(seed)
    points, normals, owner = _sample(meshes, config.surface_candidates, rng)

    lo, hi = np.min([m.bounds[0] for m in meshes], axis=0), np.max([m.bounds[1] for m in meshes], axis=0)
    n_uniform = round(config.query_points * config.uniform_fraction)
    uniform = rng.uniform(lo - config.query_padding, hi + config.query_padding, (n_uniform, 3))
    n_near = config.query_points - n_uniform

    steps = np.linspace(config.surface_offset, config.max_thickness, config.thickness_steps)
    offsets = np.concatenate([steps, -steps])
    probes = (points[None] + offsets[:, None, None] * normals[None]).reshape(-1, 3)

    # oversampled because those around hidden surfaces are dropped once visibility is known
    near_source = rng.integers(len(points), size=NEAR_OVERSAMPLING * n_near)
    sigma = np.asarray(config.near_sigmas)[np.arange(len(near_source)) % len(config.near_sigmas)]
    near = points[near_source] + rng.standard_normal((len(near_source), 3)) * sigma[:, None]

    seen = visible_points(meshes, np.concatenate([probes, uniform, near]), config)
    probe_seen, uniform_seen, near_seen = np.split(seen, [len(probes), len(probes) + n_uniform])
    front, back = probe_seen.reshape(2, config.thickness_steps, len(points))
    exposed = front[0] | back[0]
    sheet = front[0] & back[0]
    on_shell = np.flatnonzero(exposed)
    if len(on_shell) == 0:
        raise RuntimeError("no visible surface")

    inward = np.where(front[0], back, front)
    thickness = np.where(inward.any(axis=0), steps[inward.argmax(axis=0)], config.max_thickness)
    thickness = np.where(sheet, 2 * config.sheet_half_thickness, thickness)

    # near-surface queries follow the visible shell, so hidden interiors do not waste samples
    useful = np.flatnonzero(exposed[near_source])
    useful = useful[:n_near] if len(useful) >= n_near else rng.choice(useful, n_near)
    queries = np.concatenate([uniform, near[useful]])
    occupied = ~np.concatenate([uniform_seen, near_seen[useful]])
    if sheet.any():
        # single-sided panels enclose no volume, so they are given a minimum thickness
        dense = _sample(meshes, 1_000_000, rng)[0]
        dense = dense[sheet[cKDTree(points).query(dense, workers=4)[1]]]
        if len(dense):
            occupied |= np.isfinite(
                cKDTree(dense).query(queries, distance_upper_bound=config.sheet_half_thickness, workers=4)[0]
            )

    picked = rng.choice(on_shell, config.surface_points, replace=len(on_shell) < config.surface_points)
    parts = np.array([mesh_part(m) for m in meshes], dtype=np.int16)
    return {
        "query_points": queries.astype(np.float32),
        "occupancy": occupied.astype(np.uint8),
        "surface_points": points[picked].astype(np.float32),
        "surface_thin": thickness[picked] < config.thin_limit,
        "surface_thickness": thickness[picked].astype(np.float32),
        "surface_part": parts[owner[picked]],
        "visible_fraction": np.float32(len(on_shell) / len(points)),
    }
