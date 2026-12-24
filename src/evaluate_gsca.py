import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from gsca.dataset import load_split
from gsca.gaussians import load_ply
from gsca.inference import load_model, predict_hulls
from gsca.pruning import inside_hulls, prune_hulls

THIN_RANGE = 0.05
METRICS = ("iou", "thin_iou", "excess_volume", "volume_recall", "hulls")


def load_target(directory: Path) -> dict[str, np.ndarray]:
    config = json.loads((directory / "manifest.json").read_text())["config"]
    uniform = round(config["query_points"] * config["uniform_fraction"])
    with np.load(directory / "target.npz") as data:
        points, truth = data["query_points"][:uniform], data["occupancy"][:uniform] > 0
        thin = data["surface_points"][data["surface_thin"]]
    near = np.zeros(uniform, dtype=bool)
    if len(thin):
        near = np.isfinite(cKDTree(thin).query(points, distance_upper_bound=THIN_RANGE)[0])
    return {"points": points, "truth": truth, "near_thin": near}


def score(hulls: list, target: dict[str, np.ndarray]) -> dict[str, float]:
    """Volume metrics on the uniform query points; thin_iou uses only points close to thin surface."""
    truth, near = target["truth"], target["near_thin"]
    predicted = np.zeros(len(truth), dtype=bool)
    if hulls:
        predicted = inside_hulls(hulls, target["points"]).any(axis=0)
    shared, union = predicted & truth, predicted | truth
    occupied = max(1, truth.sum())
    return {
        "iou": float(shared.sum() / max(1, union.sum())),
        "thin_iou": float((shared & near).sum() / max(1, (union & near).sum())) if near.any() else float("nan"),
        "excess_volume": float((predicted & ~truth).sum() / occupied),
        "volume_recall": float(shared.sum() / occupied),
        "hulls": float(len(hulls)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a trained model against collider targets.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--gaussians", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=None, help="split json (default: every object in --targets)")
    parser.add_argument("--subset", default="val", help="part of the split to score (default val)")
    parser.add_argument("--profiles", default="clean", help="comma-separated gaussian profiles")
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--tolerance", type=float, default=0.0, help="share of the union pruning may give up (default 0)")
    parser.add_argument("--out", type=Path, required=True, help="json file with one row per cloud")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.split is None:
        names = sorted(path.parent.name for path in args.targets.glob("*/target.npz"))
    else:
        names = load_split(args.split, args.subset)
    model, config = load_model(args.checkpoint, args.device)
    rows = []
    for name in names:
        target = load_target(args.targets / name)
        for profile in args.profiles.split(","):
            path = args.gaussians / name / profile / "gs.ply"
            if not path.is_file():
                continue
            cloud = load_ply(path)
            hulls, _ = predict_hulls(model, cloud, config.data.tokens, args.budget, seed=args.seed)
            hulls = prune_hulls(hulls, cloud.means, cloud.opacities, args.tolerance, args.seed)
            rows.append({"model": name, "profile": profile, **score(hulls, target)})
    if not rows:
        parser.exit(1, "no gaussian clouds found\n")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=2) + "\n")
    for profile in args.profiles.split(","):
        found = [row for row in rows if row["profile"] == profile]
        if found:
            means = " | ".join(f"{key} {np.nanmean([row[key] for row in found]):.3f}" for key in METRICS)
            print(f"{profile} ({len(found)}): {means}")


if __name__ == "__main__":
    main()
