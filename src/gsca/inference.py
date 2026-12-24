from pathlib import Path

import numpy as np
import torch

from .config import Config
from .export import Hull, build_hull
from .gaussians import GaussianCloud, estimate_frame, sample_tokens
from .model import GSCANet


def load_model(checkpoint: Path, device: str) -> tuple[GSCANet, Config]:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = Config.from_dict(state["config"])
    model = GSCANet(config.model).to(device).eval()
    model.load_state_dict(state["model"])
    return model, config


@torch.no_grad()
def predict_hulls(
    model: GSCANet,
    cloud: GaussianCloud,
    tokens: int,
    budget: int | None = None,
    threshold: float = 0.5,
    seed: int = 0,
) -> tuple[list[Hull], int]:
    """Hulls above the existence threshold in the cloud's own frame, and how many degenerate ones were dropped."""
    device = next(model.parameters()).device
    frame = estimate_frame(cloud)
    picked = cloud.select(sample_tokens(cloud, tokens, np.random.default_rng(seed))).normalized(frame)
    batch = {name: torch.from_numpy(value)[None].to(device) for name, value in picked.arrays().items()}
    prediction = {name: value[0].cpu() for name, value in model(batch, budget).items()}

    existence = prediction["existence_logits"].sigmoid()
    confidence = prediction["confidence_logits"].sigmoid()
    owner = prediction["assignment_logits"].argmax(dim=-1)[prediction["surface_logits"] > 0]
    support = torch.bincount(owner, minlength=len(existence))
    vertices = frame.invert(prediction["vertices"].double().numpy())
    kept = [int(k) for k in torch.nonzero(existence > threshold)[:, 0]]
    hulls = [build_hull(vertices[k], float(existence[k]), float(confidence[k]), int(support[k])) for k in kept]
    valid = [hull for hull in hulls if hull is not None]
    return valid, len(hulls) - len(valid)
