from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .gaussians import GaussianCloud

UP_AXIS = 1
MAX_YAW_DEG = 20.0
MAX_STRETCH = 1.3
COLOR_GAIN = 0.3


@dataclass(frozen=True)
class Augmentation:
    """One linear map and one color change per object, shared by all of its clouds and targets."""

    matrix: np.ndarray
    gain: np.ndarray
    shift: np.ndarray

    @classmethod
    def random(cls, rng: np.random.Generator) -> "Augmentation":
        yaw = Rotation.from_rotvec(np.radians(rng.uniform(-MAX_YAW_DEG, MAX_YAW_DEG)) * np.eye(3)[UP_AXIS])
        stretch = np.exp(rng.uniform(-1.0, 1.0, 3) * np.log(MAX_STRETCH))
        mirror = np.where(rng.random(3) < 0.5, -1.0, 1.0)
        mirror[UP_AXIS] = 1.0
        return cls(
            matrix=yaw.as_matrix() @ np.diag(stretch * mirror),
            gain=rng.uniform(1.0 - COLOR_GAIN, 1.0 + COLOR_GAIN, 3),
            shift=rng.uniform(-COLOR_GAIN, COLOR_GAIN) / 2.0 * np.ones(3),
        )

    def points(self, points: np.ndarray) -> np.ndarray:
        return (points @ self.matrix.T).astype(np.float32)

    def cloud(self, cloud: GaussianCloud) -> GaussianCloud:
        w, x, y, z = cloud.quats.T
        axes = Rotation.from_quat(np.stack([x, y, z, w], axis=1)).as_matrix() * cloud.scales[:, None]
        rotation, scales, _ = np.linalg.svd(self.matrix @ axes)
        rotation[:, :, 2] *= np.linalg.det(rotation)[:, None]
        x, y, z, w = Rotation.from_matrix(rotation).as_quat().T
        return GaussianCloud(
            means=self.points(cloud.means),
            scales=scales.astype(np.float32),
            quats=np.stack([w, x, y, z], axis=1).astype(np.float32),
            opacities=cloud.opacities,
            colors=np.clip(cloud.colors * self.gain + self.shift, 0.0, 1.0).astype(np.float32),
        )
