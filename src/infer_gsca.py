import argparse
from pathlib import Path

import numpy as np
import torch

from gsca.config import Config
from gsca.export import build_hull, export_collider
from gsca.gaussians import estimate_frame, load_ply, sample_tokens
from gsca.model import GSCANet


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Convert one gaussian splat ply into a compound convex collider.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="gaussian splat ply")
    parser.add_argument("--out", type=Path, required=True, help="output directory (obj, urdf, mjcf, json)")
    parser.add_argument("--budget", type=int, default=None, help="maximum number of hulls (default: all model slots)")
    parser.add_argument("--threshold", type=float, default=0.5, help="existence threshold (default 0.5)")
    parser.add_argument(
        "--target-size", type=float, default=None, help="rescale the collider's longest side to this length"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = Config.from_dict(checkpoint["config"])
    model = GSCANet(config.model).to(args.device).eval()
    model.load_state_dict(checkpoint["model"])

    cloud = load_ply(args.input)
    frame = estimate_frame(cloud)
    tokens = cloud.select(sample_tokens(cloud, config.data.tokens, np.random.default_rng(args.seed))).normalized(frame)
    batch = {name: torch.from_numpy(value)[None].to(args.device) for name, value in tokens.arrays().items()}
    prediction = {name: value[0].cpu() for name, value in model(batch, args.budget).items()}

    existence = prediction["existence_logits"].sigmoid()
    confidence = prediction["confidence_logits"].sigmoid()
    owner = prediction["assignment_logits"].argmax(dim=-1)[prediction["surface_logits"] > 0]
    support = torch.bincount(owner, minlength=len(existence))
    vertices = frame.invert(prediction["vertices"].double().numpy())
    kept = [int(k) for k in torch.nonzero(existence > args.threshold)[:, 0]]
    hulls = [build_hull(vertices[k], float(existence[k]), float(confidence[k]), int(support[k])) for k in kept]
    valid = [hull for hull in hulls if hull is not None]
    if not valid:
        parser.exit(1, f"no hull above existence threshold {args.threshold}\n")
    if args.target_size is not None:
        points = np.concatenate([hull.vertices for hull in valid])
        factor = args.target_size / float(np.ptp(points, axis=0).max())
        valid = [build_hull(h.vertices * factor, h.existence, h.confidence, h.support) for h in valid]
    export_collider(valid, args.out, name=args.input.stem)
    print(f"hulls: {len(valid)} | degenerate dropped: {len(hulls) - len(valid)} | out: {args.out}")


if __name__ == "__main__":
    main()
