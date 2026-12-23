from dataclasses import dataclass
from pathlib import Path

import numpy as np

from common.splat_ply import SH_C0, SplatTable

FIELDS = ("means", "scales", "quats", "opacities", "colors")


@dataclass(frozen=True)
class Frame:
    center: np.ndarray
    scale: float

    def apply(self, points: np.ndarray) -> np.ndarray:
        return ((points - self.center) / self.scale).astype(np.float32)

    def invert(self, points: np.ndarray) -> np.ndarray:
        return points * self.scale + self.center


@dataclass(frozen=True)
class GaussianCloud:
    means: np.ndarray
    scales: np.ndarray
    quats: np.ndarray
    opacities: np.ndarray
    colors: np.ndarray

    def __len__(self) -> int:
        return len(self.means)

    def select(self, index: np.ndarray) -> "GaussianCloud":
        return GaussianCloud(**{name: getattr(self, name)[index] for name in FIELDS})

    def normalized(self, frame: Frame) -> "GaussianCloud":
        return GaussianCloud(
            means=frame.apply(self.means),
            scales=(self.scales / frame.scale).astype(np.float32),
            quats=self.quats,
            opacities=self.opacities,
            colors=self.colors,
        )

    def arrays(self) -> dict[str, np.ndarray]:
        return {name: getattr(self, name) for name in FIELDS}


def load_ply(path: Path) -> GaussianCloud:
    table = SplatTable(path)
    quats = table.columns("rot_0", "rot_1", "rot_2", "rot_3")
    return GaussianCloud(
        means=table.columns("x", "y", "z"),
        scales=np.exp(table.columns("scale_0", "scale_1", "scale_2")),
        quats=quats / np.clip(np.linalg.norm(quats, axis=1, keepdims=True), 1e-8, None),
        opacities=1.0 / (1.0 + np.exp(-table.columns("opacity")[:, 0])),
        colors=np.clip(table.columns("f_dc_0", "f_dc_1", "f_dc_2") * SH_C0 + 0.5, 0.0, 1.0),
    )


def estimate_frame(cloud: GaussianCloud, quantile: float = 0.01) -> Frame:
    lo, hi = np.empty(3), np.empty(3)
    for axis in range(3):
        order = np.argsort(cloud.means[:, axis])
        mass = np.cumsum(cloud.opacities[order], dtype=np.float64)
        picks = np.searchsorted(mass, [quantile * mass[-1], (1.0 - quantile) * mass[-1]])
        lo[axis], hi[axis] = cloud.means[order[np.minimum(picks, len(order) - 1)], axis]
    scale = float((hi - lo).max())
    if not scale > 0:
        raise ValueError("degenerate gaussian cloud extent")
    return Frame(center=(lo + hi) / 2.0, scale=scale)


def draw(rng: np.random.Generator, available: int, count: int) -> np.ndarray:
    """Random indices, repeated only when there are too few to choose from."""
    return rng.choice(available, size=count, replace=available < count)


def sample_tokens(cloud: GaussianCloud, count: int, rng: np.random.Generator) -> np.ndarray:
    return draw(rng, len(cloud), count)
