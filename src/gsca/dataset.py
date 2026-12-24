"""Training data contract.

<targets>/<model-hash>/target.npz
    query_points [Q,3], occupancy [Q] in {0,1}, surface_points [S,3], optional surface_thin [S] bool
<gaussians>/<model-hash>/<profile>/gs.ply
<gaussians>/<model-hash>/<profile>/labels.npz (optional)
    is_surface [N] in {0,1}, row-aligned with gs.ply; clouds without it give no artifact supervision

Targets and clouds share the canonical mesh frame. Each cloud is then normalized by its own statistics and the
same transform is applied to its targets, so training matches inference where no mesh is available.
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .augment import Augmentation
from .config import DataConfig
from .gaussians import draw, estimate_frame, load_ply, sample_tokens

UNKNOWN_LABEL = -1.0


def load_split(path: Path, name: str) -> list[str]:
    split = json.loads(Path(path).read_text())
    if name not in split:
        raise ValueError(f"split '{name}' not found in {path}")
    seen: dict[str, str] = {}
    for part, ids in split.items():
        for model_id in ids:
            if seen.setdefault(model_id, part) != part:
                raise ValueError(f"model {model_id} appears in both '{seen[model_id]}' and '{part}'")
    return list(split[name])


class ColliderDataset(Dataset):
    def __init__(
        self, targets: Path, gaussians: Path, model_ids: list[str], config: DataConfig, train: bool, seed: int = 0
    ):
        self.targets = Path(targets)
        self.gaussians = Path(gaussians)
        self.model_ids = model_ids
        self.config = config
        self.train = train
        self.seed = seed
        if not model_ids:
            raise ValueError("empty model list")
        profiles = (config.clean_profile, *config.degraded_profiles)
        required = [self.targets / model_id / "target.npz" for model_id in model_ids]
        required += [self.gaussians / model_id / name / "gs.ply" for model_id in model_ids for name in profiles]
        missing = [path for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} missing files, first: {missing[0]}")

    def __len__(self) -> int:
        return len(self.model_ids)

    def __getitem__(self, index: int) -> list[dict]:
        config = self.config
        # torch's per-worker, per-epoch seed drives training; evaluation draws the same points every time
        rng = np.random.default_rng(int(torch.randint(1 << 62, ())) if self.train else [self.seed, index])
        model_id = self.model_ids[index]
        with np.load(self.targets / model_id / "target.npz") as data:
            queries = draw(rng, len(data["query_points"]), config.query_points)
            surface = draw(rng, len(data["surface_points"]), config.surface_points)
            query_points = data["query_points"][queries]
            occupancy = data["occupancy"][queries].astype(np.float32)
            surface_points = data["surface_points"][surface]
            thin = data["surface_thin"][surface] if "surface_thin" in data else np.zeros(len(surface), dtype=bool)

        augmentation = Augmentation.random(rng) if self.train and config.augment else None
        if augmentation is not None:
            query_points, surface_points = augmentation.points(query_points), augmentation.points(surface_points)

        profiles = [config.clean_profile]
        if self.train and config.degraded_profiles:
            profiles.append(config.degraded_profiles[rng.integers(len(config.degraded_profiles))])
        elif not self.train:
            profiles.extend(config.degraded_profiles)

        views = []
        for profile in profiles:
            directory = self.gaussians / model_id / profile
            cloud = load_ply(directory / "gs.ply")
            labels = np.full(len(cloud), UNKNOWN_LABEL, dtype=np.float32)
            if (directory / "labels.npz").is_file():
                with np.load(directory / "labels.npz") as data:
                    labels = data["is_surface"].astype(np.float32)
                if len(labels) != len(cloud):
                    raise ValueError(f"labels.npz does not match gs.ply in {directory}")
            tokens = sample_tokens(cloud, config.tokens, rng)
            picked = cloud.select(tokens)
            if augmentation is not None:
                cloud = replace(cloud, means=augmentation.points(cloud.means))
                picked = augmentation.cloud(picked)
            frame = estimate_frame(cloud)
            arrays = picked.normalized(frame).arrays()
            views.append(
                {
                    "cloud": {name: torch.from_numpy(value) for name, value in arrays.items()},
                    "target": {
                        "query_points": torch.from_numpy(frame.apply(query_points)),
                        "occupancy": torch.from_numpy(occupancy),
                        "surface_points": torch.from_numpy(frame.apply(surface_points)),
                        "surface_thin": torch.from_numpy(thin.astype(bool)),
                        "surface_label": torch.from_numpy(labels[tokens]),
                    },
                }
            )
        return views
