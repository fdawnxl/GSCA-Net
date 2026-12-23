import argparse
import dataclasses
import sys
from pathlib import Path

from common.workspace import list_models, parse_model_list, sample_models
from gs3d.filter import FilterConfig
from gs3d.profiles import DERIVED_PROFILES, TRAIN_PROFILES
from gs3d.variants import derive_variant, is_stale_variant, is_valid_variant, train_variant


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train object-level 3D Gaussian Splatting models from a workspace dataset. "
        "Each model is rendered on known cameras, trained with gsplat, cleaned by self-statistical "
        "filters, and exported to <train-root>/<model-hash>/<profile>/ (gs.ply, cameras.json, manifest.json).",
    )
    parser.add_argument("--workspace", type=Path, required=True, help="workspace dataset root directory")
    parser.add_argument("--train-root", type=Path, required=True, help="output root directory for trained gaussians")
    parser.add_argument(
        "--profile",
        choices=sorted(TRAIN_PROFILES | DERIVED_PROFILES),
        default="clean",
        help="variant to produce (default clean); "
        f"{', '.join(DERIVED_PROFILES)} are derived from a finished clean variant",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--models", type=str, default=None, help="comma-separated model hashes to train")
    group.add_argument("--ratio", type=float, default=None, help="train a random fraction of models, e.g. 0.6")
    group.add_argument("--count", type=int, default=None, help="train a random subset of N models")
    parser.add_argument("--seed", type=int, default=0, help="random seed for subset sampling and training (default 0)")
    parser.add_argument(
        "--on-exists",
        choices=["skip", "overwrite"],
        default="skip",
        help="policy when trained data already exists for a model (default skip)",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=None,
        help="override profile training iterations; densification stops at half of them at the latest",
    )
    parser.add_argument("--width", type=int, default=None, help="override profile render/train resolution")
    args = parser.parse_args()

    derived = args.profile in DERIVED_PROFILES
    if derived and (args.iters is not None or args.width is not None):
        parser.error(f"--iters and --width do not apply to '{args.profile}', which reuses a finished variant")
    profile = (DERIVED_PROFILES if derived else TRAIN_PROFILES)[args.profile]
    produce = derive_variant if derived else train_variant
    if args.iters is not None:
        profile = dataclasses.replace(
            profile, iters=args.iters, refine_stop_iter=min(profile.refine_stop_iter, args.iters // 2)
        )
    if args.width is not None:
        profile = dataclasses.replace(profile, width=args.width)

    known = list_models(args.workspace)
    if not known:
        parser.error(f"no models found in {args.workspace}")
    try:
        if args.models is not None:
            model_ids = parse_model_list(args.models, known)
        else:
            model_ids = sample_models(known, args.ratio, args.count, args.seed)
    except ValueError as exc:
        parser.error(str(exc))

    args.train_root.mkdir(parents=True, exist_ok=True)
    counts = {"trained": 0, "overwritten": 0, "skipped": 0}
    failures: list[str] = []
    for model_id in model_ids:
        variant_dir = args.train_root / model_id / profile.name
        exists = variant_dir.exists()
        usable = exists and is_valid_variant(variant_dir) and not (derived and is_stale_variant(variant_dir))
        if usable and args.on_exists == "skip":
            counts["skipped"] += 1
            continue
        try:
            produce(args.workspace / model_id, variant_dir, profile, args.seed, FilterConfig())
            counts["overwritten" if exists else "trained"] += 1
        except Exception as exc:
            failures.append(model_id)
            print(f"[failed] {model_id}: {exc}", file=sys.stderr)

    print(
        f"models: {len(model_ids)}/{len(known)} | profile: {profile.name}"
        f" | trained: {counts['trained']} | overwritten: {counts['overwritten']} | skipped: {counts['skipped']}"
    )
    if failures:
        print(f"failed models ({len(failures)}): {', '.join(failures[:20])}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
