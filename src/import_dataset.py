import argparse
import hashlib
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from common.workspace import (
    MANIFEST_NAME,
    MODEL_FILES,
    read_manifest,
    replace_directory,
    sample_models,
    timestamp,
    write_manifest,
)
from importers.obj_merge import merge_objs, untextured_materials, write_obj_model
from importers.partnet import load_category, load_parts, locate_geometry
from importers.textures import ensure_texture_pool


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    models_container: str


SPECS = {spec.name: spec for spec in [DatasetSpec(name="partnet-mobility", models_container=".")]}


def is_valid_import(model_dir: Path) -> bool:
    manifest = read_manifest(model_dir)
    if manifest is None:
        return False
    model_format = manifest.get("format")
    if model_format == "obj" and "parts" not in manifest:
        return False
    if (
        manifest.get("hash") != model_dir.name
        or manifest.get("hash_algorithm") != "md5"
        or model_format not in MODEL_FILES
    ):
        return False
    model_file = model_dir / MODEL_FILES[model_format]
    return model_file.is_file() and hashlib.md5(model_file.read_bytes()).hexdigest() == model_dir.name


def detect_spec(original: Path) -> DatasetSpec:
    name = original.name
    if name not in SPECS:
        raise RuntimeError(f"unknown dataset type '{name}' for {original} (known: {', '.join(sorted(SPECS))})")
    manifest = read_manifest(original)
    if manifest is None and (original / MANIFEST_NAME).exists():
        raise RuntimeError(f"corrupt {MANIFEST_NAME} in {original}")
    recorded = (manifest or {}).get("dataset")
    if recorded and recorded != name:
        raise RuntimeError(f"dataset type mismatch: directory says '{name}' but its manifest says '{recorded}'")
    return SPECS[name]


def list_source_models(original: Path, spec: DatasetSpec) -> list[str]:
    container = original / spec.models_container
    return sorted(p.name for p in container.iterdir() if p.is_dir() and (p / "textured_objs").is_dir())


def import_model(
    model_dir: Path,
    source_path: str,
    dataset_name: str,
    workspace: Path,
    get_texture_pool: Callable[[], list[Path]],
) -> str:
    model_format, geometry = locate_geometry(model_dir)
    if model_format == "obj":
        build = merge_objs(geometry)
        generic = None
        if untextured_materials(build):
            pool = get_texture_pool()
            pick = pool[int(hashlib.md5(build.obj_bytes).hexdigest(), 16) % len(pool)]
            generic = (pick.name, pick.read_bytes())
        files, texture_mode = write_obj_model(build, generic)
        texture_files = sorted(build.texture_files)
    else:
        files = {MODEL_FILES[model_format]: geometry[0].read_bytes()}
        texture_mode, texture_files = "embedded", []

    model_hash = hashlib.md5(files[MODEL_FILES[model_format]]).hexdigest()
    target = workspace / model_hash
    exists = target.exists()
    if exists and is_valid_import(target):
        return "skipped"
    category, model_name = load_category(model_dir)
    with replace_directory(target) as staging:
        for name, data in files.items():
            (staging / name).write_bytes(data)
        write_manifest(
            staging,
            {
                "schema_version": 1,
                "hash": model_hash,
                "hash_algorithm": "md5",
                "hash_input": "model file content",
                "format": model_format,
                "files": sorted(files),
                "source": {"dataset": dataset_name, "model_id": model_dir.name, "path": source_path},
                "category": category,
                "name": model_name,
                "parts": load_parts(model_dir, geometry) if model_format == "obj" else [],
                "textures": {"mode": texture_mode, "files": texture_files},
                "imported_at": timestamp(),
            },
        )
    return "overwritten" if exists else "imported"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import models from an original dataset directory into a workspace dataset. "
        "Each model lands in <workspace>/<md5-of-model>/ with unified file names (model.obj / model.glb) "
        "plus manifest.json; sidecar files (materials, textures) sit next to the model file.",
    )
    parser.add_argument("--original", type=Path, required=True, help="original dataset directory (single dataset)")
    parser.add_argument("--workspace", type=Path, required=True, help="workspace dataset root directory")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ratio", type=float, default=None, help="import a random fraction of models, e.g. 0.6")
    group.add_argument("--count", type=int, default=None, help="import a random subset of N models")
    parser.add_argument("--seed", type=int, default=0, help="random seed controlling subset sampling (default 0)")
    parser.add_argument(
        "--texture-dir",
        type=Path,
        default=None,
        help="generic texture pool directory (default <workspace>/.texture_pool); "
        "CC0 textures are downloaded on demand for materials without textures",
    )
    args = parser.parse_args()

    try:
        spec = detect_spec(args.original)
        known = list_source_models(args.original, spec)
        if not known:
            raise ValueError(f"no models found in {args.original}")
        model_ids = sample_models(known, args.ratio, args.count, args.seed)
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    args.workspace.mkdir(parents=True, exist_ok=True)
    texture_dir = args.texture_dir or args.workspace / ".texture_pool"
    pool: list[Path] = []

    def get_texture_pool() -> list[Path]:
        if not pool:
            pool.extend(ensure_texture_pool(texture_dir))
        return pool

    counts = {"imported": 0, "overwritten": 0, "skipped": 0}
    failures: list[str] = []
    for model_id in model_ids:
        model_dir = args.original / spec.models_container / model_id
        source_path = str(Path(spec.models_container) / model_id)
        try:
            counts[import_model(model_dir, source_path, spec.name, args.workspace, get_texture_pool)] += 1
        except Exception as exc:
            failures.append(model_id)
            print(f"[failed] {model_id}: {exc}", file=sys.stderr)

    print(
        f"dataset: {spec.name} | models: {len(model_ids)}/{len(known)} "
        f"| imported: {counts['imported']} | overwritten: {counts['overwritten']} | skipped: {counts['skipped']}"
    )
    if failures:
        print(f"failed models ({len(failures)}): {', '.join(failures[:20])}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
