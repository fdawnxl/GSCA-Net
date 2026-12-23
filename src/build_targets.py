import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np

from common.workspace import (
    list_models,
    load_model_manifest,
    parse_model_list,
    read_manifest,
    replace_directory,
    timestamp,
    write_manifest,
)
from gs3d.scene import canonicalize, load_scene, scene_meshes
from targets.shell import ShellConfig, build_shell

SCHEMA_VERSION = 1


def is_valid_target(target_dir: Path) -> bool:
    manifest = read_manifest(target_dir)
    return (
        manifest is not None
        and manifest.get("schema_version") == SCHEMA_VERSION
        and (target_dir / "target.npz").is_file()
    )


def build_target(model_dir: Path, target_dir: Path, seed: int, config: ShellConfig) -> None:
    source = load_model_manifest(model_dir)
    parts = source.get("parts")
    if parts is None:
        raise RuntimeError("imported without part records; import it again")
    scene = load_scene(model_dir, source["format"])
    canonical = canonicalize(scene)
    arrays = build_shell(scene_meshes(scene), config, seed)
    visible_fraction = float(arrays.pop("visible_fraction"))

    with replace_directory(target_dir) as staging:
        np.savez_compressed(staging / "target.npz", **arrays)
        write_manifest(
            staging,
            {
                "schema_version": SCHEMA_VERSION,
                "type": "collider-target",
                "model_hash": model_dir.name,
                "source": source.get("source"),
                "category": source.get("category"),
                "canonical": canonical,
                "articulated_parts": "merged in their rest pose; surface_part indexes the parts list",
                "parts": parts,
                "stats": {
                    "visible_surface_fraction": round(visible_fraction, 4),
                    "occupied_query_fraction": round(float(arrays["occupancy"].mean()), 4),
                    "thin_surface_fraction": round(float(arrays["surface_thin"].mean()), 4),
                },
                "config": dataclasses.asdict(config),
                "seed": seed,
                "built_at": timestamp(),
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build collider ground truth from a workspace dataset. Space no camera can see counts as solid. "
        "Writes <targets>/<model-hash>/ (target.npz, manifest.json)."
    )
    parser.add_argument("--workspace", type=Path, required=True, help="workspace dataset root directory")
    parser.add_argument("--targets", type=Path, required=True, help="output root directory")
    parser.add_argument("--models", type=str, default=None, help="comma-separated model hashes (default all)")
    parser.add_argument("--seed", type=int, default=0, help="random seed for point sampling (default 0)")
    parser.add_argument(
        "--on-exists", choices=["skip", "overwrite"], default="skip", help="policy for finished targets (default skip)"
    )
    args = parser.parse_args()

    known = list_models(args.workspace)
    if not known:
        parser.error(f"no models found in {args.workspace}")
    try:
        model_ids = known if args.models is None else parse_model_list(args.models, known)
    except ValueError as exc:
        parser.error(str(exc))

    built = skipped = 0
    failures: list[str] = []
    for model_id in model_ids:
        target_dir = args.targets / model_id
        if args.on_exists == "skip" and is_valid_target(target_dir):
            skipped += 1
            continue
        try:
            build_target(args.workspace / model_id, target_dir, args.seed, ShellConfig())
            built += 1
        except Exception as exc:
            failures.append(model_id)
            print(f"[failed] {model_id}: {exc}", file=sys.stderr)
    print(f"models: {len(model_ids)} | built: {built} | skipped: {skipped} | failed: {len(failures)}")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
