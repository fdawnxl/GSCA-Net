"""Gaussian variants of one model: <train-root>/<model-hash>/<profile>/ with gs.ply, cameras.json and manifest.json."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import trimesh

from common.splat_ply import SplatTable
from common.workspace import load_model_manifest, read_manifest, replace_directory, timestamp, write_manifest

from .cameras import CAMERA_FOV_DEG, CAMERA_RADIUS, make_cameras
from .degrade import OPERATIONS
from .filter import FilterConfig, filter_gaussians
from .profiles import DERIVED_PROFILES, DerivedProfile, TrainProfile
from .render import render_views, visible_surface
from .scene import canonicalize, load_scene, sample_surface, scene_meshes, surface_area
from .train import PARAM_NAMES, evaluate_arrays, split_views, train_gaussians

QUALITY_PSNR_MIN = 20.0
INIT_OVERSAMPLING = 4
VISIBILITY_WIDTH = 1600


def is_valid_variant(variant_dir: Path) -> bool:
    if not (variant_dir / "gs.ply").is_file() or not (variant_dir / "cameras.json").is_file():
        return False
    manifest = read_manifest(variant_dir)
    return (
        manifest is not None
        and manifest.get("schema_version") == 1
        and manifest.get("gaussians", {}).get("kept", 0) > 0
    )


def is_stale_variant(variant_dir: Path) -> bool:
    """True for a derived variant whose base has been retrained or is unknown."""
    base = read_manifest(variant_dir.parent / DERIVED_PROFILES[variant_dir.name].base)
    origin = (read_manifest(variant_dir) or {}).get("derived_from") or {}
    return base is None or origin.get("trained_at") != base.get("trained_at")


def train_variant(
    model_dir: Path, variant_dir: Path, profile: TrainProfile, seed: int, filter_config: FilterConfig
) -> None:
    source = load_model_manifest(model_dir)
    scene = load_scene(model_dir, source["format"])
    canonical = canonicalize(scene)
    viewmats, Ks = make_cameras(profile.n_views, profile.width, profile.min_elevation_deg)
    images = render_views(scene, viewmats, profile.width)
    points, colors, visible_fraction = _initial_points(scene, viewmats[split_views(len(viewmats))[0]], profile, seed)
    area_per_point = surface_area(scene) * visible_fraction / len(points)

    result = train_gaussians(images, viewmats, Ks, profile.width, points, colors, area_per_point, profile, seed)
    kept, keep, filter_stats = _filter(result, filter_config)
    metrics = evaluate_arrays(kept, images, viewmats, Ks, profile.width, result["eval_idx"], profile.sh_degree)

    cameras = {
        "width": profile.width,
        "height": profile.width,
        "fov_deg": CAMERA_FOV_DEG,
        "radius": CAMERA_RADIUS,
        "convention": "viewmats are world-to-camera OpenCV (x right, y down, z forward)",
        "n_views": profile.n_views,
        "n_train": result["train_size"],
        "n_eval": result["eval_size"],
        "eval_idx": result["eval_idx"],
        "viewmats": viewmats.tolist(),
        "Ks": Ks.tolist(),
    }
    manifest = {
        "schema_version": 1,
        "type": "gs3d-train",
        "model_hash": model_dir.name,
        "source": _source_summary(source),
        "profile": {"name": profile.name, "params": dataclasses.asdict(profile)},
        "canonical": canonical,
        "cameras": {
            "width": profile.width,
            "n_views": profile.n_views,
            "fov_deg": CAMERA_FOV_DEG,
            "radius": CAMERA_RADIUS,
            "min_elevation_deg": profile.min_elevation_deg,
        },
        "gaussians": {"init": len(points), "trained": len(result["means"]), "kept": int(keep.sum())},
        "visible_surface": visible_fraction,
        "filter": {"config": dataclasses.asdict(filter_config), "stats": filter_stats},
        "metrics": {"pre_filter": result["metrics_pre_filter"], "post_filter": metrics},
        "quality_psnr_min": QUALITY_PSNR_MIN,
        "quality_ok": metrics["psnr"] >= QUALITY_PSNR_MIN,
        "derived_from": None,
        "seed": seed,
        "trained_at": timestamp(),
    }
    _write_variant(variant_dir, kept, json.dumps(cameras, indent=2) + "\n", manifest)


def _initial_points(
    scene: trimesh.Scene, viewmats: np.ndarray, profile: TrainProfile, seed: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Surface samples limited to what training sees; elsewhere they would get no gradient and expose hidden shape."""
    points, colors = sample_surface(scene, profile.init_points * INIT_OVERSAMPLING, seed=seed)
    visible = np.flatnonzero(visible_surface(scene_meshes(scene), points, viewmats, VISIBILITY_WIDTH))
    if len(visible) == 0:
        raise RuntimeError("no surface is visible from the training views")
    count = min(profile.init_points, len(visible))
    picked = np.random.default_rng(seed).choice(visible, count, replace=False)
    return points[picked], colors[picked], len(visible) / len(points)


def derive_variant(
    model_dir: Path, variant_dir: Path, profile: DerivedProfile, seed: int, filter_config: FilterConfig
) -> None:
    """Degrade a finished variant, then filter it, in the order a real capture would go through."""
    source = load_model_manifest(model_dir)
    base_dir = variant_dir.parent / profile.base
    if not is_valid_variant(base_dir):
        raise RuntimeError(f"profile '{profile.name}' needs a finished '{profile.base}' variant; train that one first")
    base = read_manifest(base_dir)
    cameras_text = (base_dir / "cameras.json").read_text()
    cameras = json.loads(cameras_text)

    params = _load_params(base_dir / "gs.ply")
    source_count = len(params["means"])
    rng = np.random.default_rng([seed, int(model_dir.name[:8], 16)])
    params, is_surface = OPERATIONS[profile.operation](params, rng, **profile.params)
    kept, keep, filter_stats = _filter(params, filter_config)

    scene = load_scene(model_dir, source["format"])
    canonicalize(scene)
    held_out = cameras["eval_idx"]
    viewmats, Ks = (np.asarray(cameras[name], dtype=np.float32)[held_out] for name in ("viewmats", "Ks"))
    width = cameras["width"]
    images = render_views(scene, viewmats, width)
    views, sh_degree = list(range(len(held_out))), base["profile"]["params"]["sh_degree"]
    before, after = (evaluate_arrays(p, images, viewmats, Ks, width, views, sh_degree) for p in (params, kept))

    manifest = {
        **base,
        "source": _source_summary(source),
        "profile": {"name": profile.name, "params": dataclasses.asdict(profile)},
        "gaussians": {"init": source_count, "trained": len(keep), "kept": int(keep.sum())},
        "filter": {"config": dataclasses.asdict(filter_config), "stats": filter_stats},
        "metrics": {"pre_filter": before, "post_filter": after},
        "quality_ok": after["psnr"] >= QUALITY_PSNR_MIN,
        "derived_from": {
            "profile": profile.base,
            "trained_at": base["trained_at"],
            "artifacts_kept": int((~is_surface[keep]).sum()),
        },
        "seed": seed,
        "trained_at": timestamp(),
    }
    _write_variant(variant_dir, kept, cameras_text, manifest, is_surface[keep])


def _filter(params: dict, config: FilterConfig) -> tuple[dict, np.ndarray, dict]:
    keep, stats = filter_gaussians(params["means"], params["scales"], params["quats"], params["opacities"], config)
    if not keep.any():
        raise RuntimeError("filter removed all gaussians")
    return {name: params[name][keep] for name in PARAM_NAMES}, keep, stats


def _source_summary(source: dict) -> dict:
    origin = source.get("source", {})
    return {
        "dataset": origin.get("dataset"),
        "model_id": origin.get("model_id"),
        "path": origin.get("path"),
        "category": source.get("category"),
        "name": source.get("name"),
        "texture_mode": source.get("textures", {}).get("mode"),
    }


def _write_variant(
    variant_dir: Path, params: dict, cameras_text: str, manifest: dict, is_surface: np.ndarray | None = None
) -> None:
    with replace_directory(variant_dir) as staging:
        _export_params(params, staging / "gs.ply")
        if is_surface is not None:
            np.savez_compressed(staging / "labels.npz", is_surface=is_surface.astype(np.uint8))
        (staging / "cameras.json").write_text(cameras_text)
        write_manifest(staging, manifest)


def _load_params(path: Path) -> dict:
    """Read back a file written by _export_params, keeping log scales, logit opacities and all SH bands."""
    table = SplatTable(path)
    rest = table.numbered("f_rest_")
    rest = rest.reshape(len(rest), 3, -1).transpose(0, 2, 1)
    return {
        "means": table.columns("x", "y", "z"),
        "scales": table.numbered("scale_"),
        "quats": table.numbered("rot_"),
        "opacities": table.columns("opacity")[:, 0],
        "colors": np.concatenate([table.numbered("f_dc_")[:, None], rest], axis=1),
    }


def _export_params(params: dict, path: Path) -> None:
    import torch
    from gsplat import export_splats

    tensors = {name: torch.from_numpy(np.ascontiguousarray(params[name])) for name in PARAM_NAMES}
    colors = tensors.pop("colors")
    export_splats(**tensors, sh0=colors[:, :1], shN=colors[:, 1:], format="ply", save_to=str(path))
