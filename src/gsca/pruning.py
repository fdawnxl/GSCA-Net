import numpy as np
from scipy.spatial import ConvexHull

from .export import Hull

SURFACE_MARGIN = 0.01
VOLUME_SAMPLES = 60000
SURFACE_SAMPLES = 15000
MIN_OPACITY = 0.1


def inside_hulls(hulls: list[Hull], points: np.ndarray, margin: float = 0.0) -> np.ndarray:
    """(hulls, points) mask of the points inside each hull grown by margin."""
    masks = np.zeros((len(hulls), len(points)), dtype=bool)
    for mask, hull in zip(masks, hulls):
        planes = ConvexHull(hull.vertices).equations
        mask[:] = (points @ planes[:, :3].T + planes[:, 3]).max(axis=1) <= margin
    return masks


def _loss_without_each(inside: np.ndarray, alive: list[int], total: int) -> np.ndarray:
    count = inside[alive].sum(axis=0)
    unique = (inside[alive] & (count == 1)).sum(axis=1)
    return (unique + total - (count > 0).sum()) / total


def prune_hulls(
    hulls: list[Hull], means: np.ndarray, opacities: np.ndarray, tolerance: float, seed: int = 0
) -> list[Hull]:
    """Greedily drop hulls while the union keeps 1 - tolerance of its volume and of the gaussians it covers.

    The volume share bounds the loss of overall IoU by the tolerance; the gaussian share protects thin parts, which
    hold little volume.
    """
    if tolerance <= 0 or len(hulls) < 2:
        return hulls
    rng = np.random.default_rng(seed)
    corners = np.concatenate([hull.vertices for hull in hulls])
    low, high = corners.min(axis=0), corners.max(axis=0)
    size = float((high - low).max())
    volume = inside_hulls(hulls, rng.uniform(low, high, (VOLUME_SAMPLES, 3)))
    surface = means[opacities > MIN_OPACITY]
    surface = surface[rng.permutation(len(surface))[:SURFACE_SAMPLES]]
    covered = inside_hulls(hulls, surface, SURFACE_MARGIN * size)
    volume_total, covered_total = max(1, volume.any(axis=0).sum()), max(1, covered.any(axis=0).sum())

    alive = list(range(len(hulls)))
    while len(alive) > 1:
        loss = np.maximum(
            _loss_without_each(volume, alive, volume_total), _loss_without_each(covered, alive, covered_total)
        )
        weakest = int(loss.argmin())
        if loss[weakest] > tolerance:
            break
        alive.pop(weakest)
    return [hulls[k] for k in alive]
