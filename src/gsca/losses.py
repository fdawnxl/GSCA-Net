import torch
import torch.nn.functional as F

from .config import LossConfig
from .geometry import hull_distance, hull_planes, union_distance, union_occupancy


def occupancy_loss(union: torch.Tensor, occupancy: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy(union.clamp(1e-6, 1.0 - 1e-6), occupancy)


def iou_loss(union: torch.Tensor, occupancy: torch.Tensor) -> torch.Tensor:
    shared = union * occupancy
    return 1.0 - (shared.sum(-1) / (union + occupancy - shared).sum(-1).clamp_min(1.0)).mean()


def layer_loss(prediction: dict[str, torch.Tensor], target: dict[str, torch.Tensor], config: LossConfig) -> torch.Tensor:
    """Union losses on the hulls after every refinement layer except the last, summed over layers."""
    vertices = prediction["layer_vertices"]
    layers = vertices.shape[1]
    planes = hull_planes(vertices.flatten(0, 1))
    points = target["query_points"].repeat_interleave(layers, dim=0)
    occupancy = target["occupancy"].repeat_interleave(layers, dim=0)
    existence = prediction["layer_existence_logits"].flatten(0, 1).sigmoid()
    union = union_occupancy(hull_distance(planes, points), existence, config.sharpness)
    return layers * (config.occupancy * occupancy_loss(union, occupancy) + config.iou * iou_loss(union, occupancy))


def view_losses(
    prediction: dict[str, torch.Tensor],
    cloud: dict[str, torch.Tensor],
    target: dict[str, torch.Tensor],
    config: LossConfig,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    existence = prediction["existence_logits"].sigmoid()
    occupancy = target["occupancy"]
    planes = hull_planes(prediction["vertices"])
    distance = hull_distance(planes, target["query_points"])
    inside = torch.sigmoid(-config.sharpness * distance)
    union = union_occupancy(distance, existence, config.sharpness)

    surface = hull_distance(planes, target["surface_points"])

    volume = inside.sum(-1)
    precision = ((inside * occupancy[:, None]).sum(-1) / volume.clamp_min(1e-6)).detach()
    occupied_slot = (volume > 1.0).float().detach()
    confidence = F.binary_cross_entropy_with_logits(prediction["confidence_logits"], precision, reduction="none")

    losses = {
        "occupancy": occupancy_loss(union, occupancy),
        "iou": iou_loss(union, occupancy),
        "layers": layer_loss(prediction, target, config),
        "surface": union_distance(surface, existence).abs().mean(),
        "overlap": F.relu((existence[..., None] * inside).sum(dim=1) - 1.0).mean(),
        "sparsity": existence.mean(),
        "confidence": (confidence * occupied_slot).sum() / occupied_slot.sum().clamp_min(1.0),
    }

    label = target["surface_label"]
    known = (label >= 0).float()
    artifact = F.binary_cross_entropy_with_logits(prediction["surface_logits"], label.clamp_min(0.0), reduction="none")
    losses["artifact"] = (artifact * known).sum() / known.sum().clamp_min(1.0)

    with torch.no_grad():
        to_hull = hull_distance(planes, cloud["means"])
        owner = (to_hull.clamp_min(0.0) + 2.0 * (1.0 - existence[..., None])).argmin(dim=1)
        is_surface = (label != 0).float()
    assignment = F.cross_entropy(prediction["assignment_logits"].transpose(1, 2), owner, reduction="none")
    losses["assignment"] = (assignment * is_surface).sum() / is_surface.sum().clamp_min(1.0)
    return losses, union


def total_loss(
    predictions: list[dict[str, torch.Tensor]], views: list[dict], config: LossConfig
) -> tuple[torch.Tensor, dict[str, float]]:
    """views[0] is the clean cloud; every view carries the same query points in its own normalized frame."""
    terms: dict[str, torch.Tensor] = {}
    unions = []
    for prediction, view in zip(predictions, views, strict=True):
        losses, union = view_losses(prediction, view["cloud"], view["target"], config)
        unions.append(union)
        for name, value in losses.items():
            terms[name] = terms.get(name, 0.0) + value / len(views)
    if len(unions) > 1:
        terms["consistency"] = torch.stack([F.mse_loss(union, unions[0].detach()) for union in unions[1:]]).mean()
    total = sum(getattr(config, name) * value for name, value in terms.items())
    return total, {"total": float(total.detach()), **{name: float(value.detach()) for name, value in terms.items()}}
