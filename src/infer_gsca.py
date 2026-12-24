import argparse
from pathlib import Path

import numpy as np
import torch

from gsca.export import build_hull, export_collider
from gsca.gaussians import load_ply
from gsca.inference import load_model, predict_hulls
from gsca.pruning import prune_hulls


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert one gaussian splat ply into a compound convex collider.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="gaussian splat ply")
    parser.add_argument("--out", type=Path, required=True, help="output directory (obj, urdf, mjcf, json)")
    parser.add_argument("--budget", type=int, default=None, help="maximum number of hulls (default: all model slots)")
    parser.add_argument("--threshold", type=float, default=0.5, help="existence threshold (default 0.5)")
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.0,
        help="share of the collider that pruning may give up to use fewer hulls, e.g. 0.05 (default 0, no pruning)",
    )
    parser.add_argument(
        "--target-size", type=float, default=None, help="rescale the collider's longest side to this length"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model, config = load_model(args.checkpoint, args.device)
    cloud = load_ply(args.input)
    valid, dropped = predict_hulls(model, cloud, config.data.tokens, args.budget, args.threshold, args.seed)
    if not valid:
        parser.exit(1, f"no hull above existence threshold {args.threshold}\n")
    predicted = len(valid)
    valid = prune_hulls(valid, cloud.means, cloud.opacities, args.tolerance, args.seed)
    if args.target_size is not None:
        points = np.concatenate([hull.vertices for hull in valid])
        factor = args.target_size / float(np.ptp(points, axis=0).max())
        valid = [build_hull(h.vertices * factor, h.existence, h.confidence, h.support) for h in valid]
    export_collider(valid, args.out, name=args.input.stem)
    print(f"hulls: {len(valid)} | pruned: {predicted - len(valid)} | degenerate dropped: {dropped} | out: {args.out}")


if __name__ == "__main__":
    main()
