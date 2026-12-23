import torch

from .geometry import hull_distance, hull_planes

SURFACE_TOLERANCE = 0.02


@torch.no_grad()
def collider_metrics(
    prediction: dict[str, torch.Tensor], target: dict[str, torch.Tensor], threshold: float = 0.5
) -> dict[str, torch.Tensor]:
    """Per-object metrics in the normalized frame; NaN where an object has no thin surface points."""
    planes = hull_planes(prediction["vertices"])
    active = prediction["existence_logits"].sigmoid() > threshold

    def distance(points: torch.Tensor) -> torch.Tensor:
        values = hull_distance(planes, points)
        return values.masked_fill(~active[..., None], float("inf")).amin(dim=1)

    predicted = distance(target["query_points"]) <= 0
    truth = target["occupancy"] > 0.5
    occupied = truth.sum(-1).clamp_min(1)
    covered = distance(target["surface_points"]) <= SURFACE_TOLERANCE
    thin = target["surface_thin"]
    return {
        "iou": (predicted & truth).sum(-1) / (predicted | truth).sum(-1).clamp_min(1),
        "excess_volume": (predicted & ~truth).sum(-1) / occupied,
        "volume_recall": (predicted & truth).sum(-1) / occupied,
        "surface_recall": covered.float().mean(-1),
        "thin_recall": (covered & thin).sum(-1) / thin.sum(-1),
        "hulls": active.sum(-1).float(),
    }
