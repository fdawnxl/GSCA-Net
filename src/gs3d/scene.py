from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from common.workspace import MODEL_FILES

MIN_TINT = 0.1


def load_scene(model_dir: Path, model_format: str) -> trimesh.Scene:
    scene = trimesh.load(model_dir / MODEL_FILES[model_format], force="scene")
    _share_images(scene)
    for geom in scene.geometry.values():
        if texture_image(geom) is not None and getattr(geom.visual, "uv", None) is None:
            geom.visual.uv = _box_project_uvs(geom)
    return scene


def _box_project_uvs(geom: trimesh.Trimesh) -> np.ndarray:
    normals = np.asarray(geom.vertex_normals, dtype=np.float32)
    verts = np.asarray(geom.vertices, dtype=np.float32)
    axis = np.abs(normals).argmax(axis=1)
    uv = np.empty((len(verts), 2), dtype=np.float32)
    for a in range(3):
        mask = axis == a
        pick = [i for i in range(3) if i != a]
        uv[mask] = verts[mask][:, pick] + 0.5
    return uv


def canonicalize(scene: trimesh.Scene) -> dict:
    bounds = scene.bounds
    if bounds is None:
        raise RuntimeError("scene has no bounds")
    lo, hi = bounds
    center = (lo + hi) / 2.0
    scale = float((hi - lo).max())
    if scale <= 0:
        raise RuntimeError("degenerate scene extent")
    matrix = np.eye(4)
    matrix[:3, :3] /= scale
    matrix[:3, 3] = -center / scale
    scene.apply_transform(matrix)
    return {"center": center.tolist(), "scale": scale}


def scene_meshes(scene: trimesh.Scene) -> list[trimesh.Trimesh]:
    items = []
    for node in scene.graph.nodes_geometry:
        transform, geom_name = scene.graph[node]
        source = scene.geometry[geom_name]
        if isinstance(source.visual, trimesh.visual.TextureVisuals):
            # geom.copy() would deep-copy the shared texture image once per part
            visual = trimesh.visual.TextureVisuals(uv=source.visual.uv, material=source.visual.material)
            geom = trimesh.Trimesh(source.vertices, source.faces, visual=visual, process=False)
        else:
            geom = source.copy()
        geom.apply_transform(transform)
        items.append(geom)
    return items


def texture_image(geom: trimesh.Trimesh) -> Image.Image | None:
    material = getattr(geom.visual, "material", None)
    image = getattr(material, "image", None)
    return image if image is not None else getattr(material, "baseColorTexture", None)


def texture_rgb(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def material_tint(geom: trimesh.Trimesh) -> np.ndarray:
    """Material Kd multiplied onto the texture; the floor keeps texture detail visible on black materials."""
    material = getattr(geom.visual, "material", None)
    if not isinstance(material, trimesh.visual.material.SimpleMaterial):
        return np.ones(3, dtype=np.float32)
    return np.maximum(np.asarray(material.diffuse[:3], dtype=np.float32) / 255.0, MIN_TINT)


def _share_images(scene: trimesh.Scene) -> None:
    shared: dict[str, Image.Image] = {}
    for geom in scene.geometry.values():
        material = getattr(geom.visual, "material", None)
        if isinstance(material, trimesh.visual.material.SimpleMaterial) and material.image is not None:
            file_name = material.image.info.get("file_path")
            if file_name is not None:
                material.image = shared.setdefault(file_name, material.image)


def vertex_colors(geom: trimesh.Trimesh) -> np.ndarray:
    colors = getattr(geom.visual, "vertex_colors", None)
    if colors is not None and len(colors) == len(geom.vertices):
        return np.asarray(colors, dtype=np.float32)[:, :3] / 255.0
    return np.full((len(geom.vertices), 3), 0.8, dtype=np.float32)


def _barycentric(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    v0 = triangles[:, 1] - triangles[:, 0]
    v1 = triangles[:, 2] - triangles[:, 0]
    v2 = points - triangles[:, 0]
    d00 = np.einsum("ij,ij->i", v0, v0)
    d01 = np.einsum("ij,ij->i", v0, v1)
    d11 = np.einsum("ij,ij->i", v1, v1)
    d20 = np.einsum("ij,ij->i", v2, v0)
    d21 = np.einsum("ij,ij->i", v2, v1)
    denom = np.clip(d00 * d11 - d01 * d01, 1e-12, None)
    w1 = (d11 * d20 - d01 * d21) / denom
    w2 = (d00 * d21 - d01 * d20) / denom
    return np.stack([1.0 - w1 - w2, w1, w2], axis=1)


def surface_area(scene: trimesh.Scene) -> float:
    return float(sum(m.area for m in scene_meshes(scene)))


def sample_surface(scene: trimesh.Scene, n_points: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    meshes = scene_meshes(scene)
    total_area = sum(max(m.area, 1e-12) for m in meshes)

    rng = np.random.default_rng(seed)
    points_parts = []
    color_parts = []
    for geom in meshes:
        count = max(1, round(n_points * max(geom.area, 1e-12) / total_area))
        samples, face_index = trimesh.sample.sample_surface(
            geom, count, seed=int(rng.integers(1 << 31))
        )
        samples = np.asarray(samples, dtype=np.float32)
        faces = geom.faces[face_index]
        weights = _barycentric(samples, geom.vertices[faces].astype(np.float64)).astype(np.float32)

        image = texture_image(geom)
        if image is not None and getattr(geom.visual, "uv", None) is not None:
            uv = np.asarray(geom.visual.uv, dtype=np.float32)[faces]
            tex_uv = np.einsum("ij,ijk->ik", weights, uv)
            texture = texture_rgb(image)
            h, w = texture.shape[:2]
            cols = np.clip((tex_uv[:, 0] * w).astype(np.int64), 0, w - 1)
            rows = np.clip(((1.0 - tex_uv[:, 1]) * h).astype(np.int64), 0, h - 1)
            colors = texture[rows, cols].astype(np.float32) / 255.0 * material_tint(geom)
        else:
            vcols = vertex_colors(geom)
            colors = np.einsum("ij,ijk->ik", weights, vcols[faces])
        points_parts.append(samples)
        color_parts.append(np.clip(colors, 0.0, 1.0))

    points = np.concatenate(points_parts, axis=0)
    colors = np.concatenate(color_parts, axis=0)
    return points, colors
