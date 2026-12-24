import argparse
import dataclasses
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from gsca.config import Config, LossConfig
from gsca.dataset import ColliderDataset, load_split
from gsca.losses import total_loss
from gsca.metrics import collider_metrics
from gsca.model import GSCANet


def to_device(views: list[dict], device: str) -> list[dict]:
    return [
        {group: {k: v.to(device, non_blocking=True) for k, v in tensors.items()} for group, tensors in view.items()}
        for view in views
    ]


def predict_views(model: GSCANet, views: list[dict], budget: int) -> list[dict[str, torch.Tensor]]:
    """One forward pass over all views; much cheaper than one pass per view because pooling is sequential."""
    clouds = [view["cloud"] for view in views]
    merged = model({name: torch.cat([cloud[name] for cloud in clouds]) for name in clouds[0]}, budget)
    chunks = {name: value.chunk(len(views)) for name, value in merged.items()}
    return [{name: parts[number] for name, parts in chunks.items()} for number in range(len(views))]


def learning_rate_factor(step: int, steps: int, warmup_fraction: float) -> float:
    warmup = max(1, round(steps * warmup_fraction))
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))


def sharpness_at(config: LossConfig, progress: float) -> float:
    return config.sharpness_start * (config.sharpness / config.sharpness_start) ** progress


def save_checkpoint(path: Path, **state) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


@torch.no_grad()
def evaluate(model: GSCANet, loader: DataLoader, profiles: list[str], device: str) -> dict[str, dict[str, float]]:
    model.eval()
    collected = {profile: defaultdict(list) for profile in profiles}
    for views in loader:
        for profile, view in zip(profiles, to_device(views, device), strict=True):
            for name, value in collider_metrics(model(view["cloud"]), view["target"]).items():
                collected[profile][name].append(value.cpu())
    model.train()
    result = {}
    for profile, metrics in collected.items():
        result[profile] = {}
        for name, values in metrics.items():
            mean = float(torch.cat(values).nanmean())
            result[profile][name] = None if math.isnan(mean) else mean
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GSCA-Net on paired gaussian clouds and collider targets.")
    parser.add_argument("--targets", type=Path, required=True, help="root of <model-hash>/target.npz")
    parser.add_argument("--gaussians", type=Path, required=True, help="root of <model-hash>/<profile>/gs.ply")
    parser.add_argument("--split", type=Path, required=True, help='json file with "train" and "val" model hash lists')
    parser.add_argument("--out", type=Path, required=True, help="run directory for config, log and checkpoints")
    parser.add_argument("--config", type=Path, default=None, help="json file overriding default config sections")
    parser.add_argument("--resume", action="store_true", help="continue from <out>/last.pt")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    last = args.out / "last.pt"
    if args.resume:
        if args.config is not None:
            parser.error("--resume uses the config stored in the checkpoint; drop --config")
        if not last.is_file():
            parser.error(f"nothing to resume: {last} not found")
        checkpoint = torch.load(last, map_location="cpu", weights_only=True)
        config = Config.from_dict(checkpoint["config"])
    else:
        if last.exists():
            parser.error(f"{last} already exists; pass --resume or choose another --out")
        checkpoint = None
        config = Config.from_dict(json.loads(args.config.read_text()) if args.config else {})

    settings = config.train
    start = checkpoint["step"] if checkpoint else 0
    torch.manual_seed(settings.seed + start)
    np.random.seed(settings.seed)
    train_set = ColliderDataset(args.targets, args.gaussians, load_split(args.split, "train"), config.data, train=True)
    val_set = ColliderDataset(
        args.targets, args.gaussians, load_split(args.split, "val"), config.data, train=False, seed=settings.seed
    )
    train_loader = DataLoader(
        train_set,
        batch_size=min(settings.batch_size, len(train_set)),
        shuffle=True,
        drop_last=True,
        num_workers=settings.workers,
        pin_memory=args.device.startswith("cuda"),
    )
    val_loader = DataLoader(val_set, batch_size=settings.batch_size, num_workers=settings.workers)
    val_profiles = [config.data.clean_profile, *config.data.degraded_profiles]

    model = GSCANet(config.model).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.lr, weight_decay=settings.weight_decay)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: learning_rate_factor(step, settings.steps, settings.warmup_fraction)
    )
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        schedule.load_state_dict(checkpoint["schedule"])

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps(config.to_dict(), indent=2) + "\n")
    parameters = sum(p.numel() for p in model.parameters())
    print(f"parameters: {parameters / 1e6:.1f}M | train: {len(train_set)} | val: {len(val_set)}")

    min_budget = min(settings.min_budget, config.model.max_hulls)
    step = start
    with open(args.out / "log.jsonl", "a") as log:
        while step < settings.steps:
            for views in train_loader:
                views = to_device(views, args.device)
                budget = int(torch.randint(min_budget, config.model.max_hulls + 1, ()))
                loss_config = dataclasses.replace(config.loss, sharpness=sharpness_at(config.loss, step / settings.steps))
                loss, terms = total_loss(predict_views(model, views, budget), views, loss_config)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss at step {step}: {terms}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), settings.grad_clip)
                optimizer.step()
                schedule.step()
                step += 1
                record = {"step": step, "loss": terms}
                if step % settings.eval_every == 0 or step == settings.steps:
                    record["val"] = evaluate(model, val_loader, val_profiles, args.device)
                    save_checkpoint(
                        last,
                        step=step,
                        config=config.to_dict(),
                        model=model.state_dict(),
                        optimizer=optimizer.state_dict(),
                        schedule=schedule.state_dict(),
                    )
                    print(json.dumps(record), flush=True)
                log.write(json.dumps(record) + "\n")
                log.flush()
                if step >= settings.steps:
                    break


if __name__ == "__main__":
    main()
