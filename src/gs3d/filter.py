from dataclasses import asdict, dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class FilterConfig:
    opacity_min: float = 0.01
    knn_k: int = 8
    link_spacing: float = 4.0
    component_min_fraction: float = 0.002
    scale_mad_lambda: float = 3.0
    oversize_reach: float = 2.0
    calibrated: bool = True


def _mad_limit(values: np.ndarray, lambda_: float) -> float:
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med))) * 1.4826
    return med + lambda_ * max(mad, 1e-12)


def _large_components(points: np.ndarray, radius: float, min_count: int) -> np.ndarray:
    pairs = cKDTree(points).query_pairs(radius, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs), dtype=bool), (pairs[:, 0], pairs[:, 1])), shape=(len(points),) * 2)
    _, label = connected_components(graph, directed=False)
    return np.bincount(label)[label] >= min_count


def _longest_axis(quats: np.ndarray, scales_log: np.ndarray) -> np.ndarray:
    w, x, y, z = (quats / np.clip(np.linalg.norm(quats, axis=1, keepdims=True), 1e-8, None)).T
    rotation = np.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        axis=1,
    ).reshape(-1, 3, 3)
    rows = np.arange(len(quats))
    longest = scales_log.argmax(axis=1)
    return rotation[rows, :, longest] * np.exp(scales_log[rows, longest])[:, None]


def filter_gaussians(
    means: np.ndarray,
    scales_log: np.ndarray,
    quats: np.ndarray,
    opacities_logit: np.ndarray,
    config: FilterConfig,
) -> tuple[np.ndarray, dict]:
    """Drop translucent gaussians, clusters detached from the object, and oversized gaussians sticking out of it.

    Size alone never removes a gaussian: large ones are legitimate on flat panels.
    """
    n = len(means)
    keep = 1.0 / (1.0 + np.exp(-opacities_logit)) >= config.opacity_min
    counts = {"translucent": n - int(keep.sum()), "detached": 0, "oversized": 0}

    if keep.sum() > config.knn_k + 1:
        log_scale_max = scales_log.max(axis=1)
        large = keep & (log_scale_max > _mad_limit(log_scale_max[keep], config.scale_mad_lambda))
        body = np.flatnonzero(keep & ~large)
        distances = cKDTree(means[body]).query(means[body], k=config.knn_k + 1)[0]
        radius = config.link_spacing * float(np.median(distances[:, 1:].mean(axis=1)))
        min_count = max(config.knn_k + 1, int(np.ceil(config.component_min_fraction * len(body))))
        attached = _large_components(means[body], radius, min_count)
        keep[body[~attached]] = False
        counts["detached"] = int((~attached).sum())

        candidates = np.flatnonzero(large)
        if len(candidates) and attached.any():
            tree = cKDTree(means[body[attached]])
            reach = config.oversize_reach * _longest_axis(quats[candidates], scales_log[candidates])
            ends = np.stack([means[candidates] - reach, means[candidates], means[candidates] + reach])
            outside = (tree.query(ends)[0] > radius).any(axis=0)
            keep[candidates[outside]] = False
            counts["oversized"] = int(outside.sum())

    kept = int(keep.sum())
    return keep, {"total": n, "kept": kept, "removed": n - kept, "reasons": counts, "config": asdict(config)}
