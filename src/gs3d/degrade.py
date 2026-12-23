"""Degraded clouds derived from a finished one.

Each function takes and returns raw gaussian parameters (log scales, logit opacities) plus a per-gaussian flag that
is true where the gaussian belongs to the object. Callers filter afterwards, as deployment does, so the artifacts
are the kinds a filter lets through: dense blobs and haze close to the surface, not isolated points.
"""

import numpy as np

Params = dict[str, np.ndarray]


def _pick(params: Params, index: np.ndarray) -> Params:
    return {name: value[index].copy() for name, value in params.items()}


def _logit(p: np.ndarray) -> np.ndarray:
    return np.log(p / (1.0 - p))


def jitter(
    params: Params, rng: np.random.Generator, noise_sigma: float, scale_bloat: float, fraction: float
) -> tuple[Params, np.ndarray]:
    count = len(params["means"])
    affected = (rng.random(count) < fraction)[:, None]
    out = dict(params)
    out["means"] = (params["means"] + rng.standard_normal((count, 3)) * noise_sigma * affected).astype(np.float32)
    out["scales"] = (params["scales"] + np.log1p(scale_bloat) * affected).astype(np.float32)
    return out, np.ones(count, dtype=bool)


def floaters(
    params: Params,
    rng: np.random.Generator,
    blobs: tuple[int, int],
    blob_fraction: tuple[float, float],
    blob_radius: tuple[float, float],
    blob_distance: tuple[float, float],
    haze_fraction: float,
    haze_distance: float,
) -> tuple[Params, np.ndarray]:
    count = len(params["means"])
    pieces, positions, opacities = [], [], []
    for _ in range(rng.integers(blobs[0], blobs[1] + 1)):
        size = round(count * rng.uniform(*blob_fraction))
        direction = rng.standard_normal(3)
        offset = direction / np.linalg.norm(direction)
        center = params["means"][rng.integers(count)] + offset * rng.uniform(*blob_distance)
        pieces.append(rng.integers(count, size=size))
        positions.append(center + rng.standard_normal((size, 3)) * rng.uniform(*blob_radius) * rng.uniform(0.4, 1.0, 3))
        opacities.append(rng.uniform(0.1, 0.9, size))
    size = round(count * haze_fraction)
    source = rng.integers(count, size=size)
    pieces.append(source)
    positions.append(params["means"][source] + rng.standard_normal((size, 3)) * haze_distance)
    opacities.append(rng.uniform(0.03, 0.4, size))

    added = _pick(params, np.concatenate(pieces))
    added["means"] = np.concatenate(positions).astype(np.float32)
    added["opacities"] = _logit(np.concatenate(opacities)).astype(np.float32)
    merged = {name: np.concatenate([value, added[name]]) for name, value in params.items()}
    return merged, np.arange(len(merged["means"])) < count


def holes(
    params: Params, rng: np.random.Generator, holes: tuple[int, int], radius: tuple[float, float]
) -> tuple[Params, np.ndarray]:
    means = params["means"]
    keep = np.ones(len(means), dtype=bool)
    for _ in range(rng.integers(holes[0], holes[1] + 1)):
        center = means[rng.integers(len(means))]
        keep &= np.linalg.norm(means - center, axis=1) > rng.uniform(*radius)
    if not keep.any():
        raise RuntimeError("holes removed the whole cloud")
    return _pick(params, np.flatnonzero(keep)), np.ones(int(keep.sum()), dtype=bool)


OPERATIONS = {"jitter": jitter, "floaters": floaters, "holes": holes}
