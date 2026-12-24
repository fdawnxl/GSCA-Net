from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class ModelConfig:
    dim: int = 256
    heads: int = 8
    local_layers: int = 3
    global_layers: int = 2
    decoder_layers: int = 4
    neighbors: int = 16
    pooled_tokens: int = 512
    max_hulls: int = 32
    hull_vertices: int = 24
    use_covariance: bool = True
    use_opacity: bool = True


@dataclass(frozen=True)
class LossConfig:
    occupancy: float = 1.0
    iou: float = 1.0
    layers: float = 0.5
    surface: float = 5.0
    overlap: float = 0.1
    sparsity: float = 0.01
    artifact: float = 0.5
    assignment: float = 0.1
    confidence: float = 0.1
    consistency: float = 0.5
    sharpness_start: float = 30.0
    sharpness: float = 300.0


@dataclass(frozen=True)
class DataConfig:
    clean_profile: str = "clean"
    degraded_profiles: tuple[str, ...] = ()
    tokens: int = 4096
    query_points: int = 2048
    surface_points: int = 1024
    augment: bool = False


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 10000
    batch_size: int = 4
    lr: float = 1e-4
    weight_decay: float = 1e-2
    warmup_fraction: float = 0.04
    grad_clip: float = 1.0
    eval_every: int = 500
    min_budget: int = 32
    workers: int = 2
    seed: int = 0


@dataclass(frozen=True)
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "Config":
        sections = {"model": ModelConfig, "loss": LossConfig, "data": DataConfig, "train": TrainConfig}
        unknown = set(values) - set(sections)
        if unknown:
            raise ValueError(f"unknown config sections: {', '.join(sorted(unknown))}")
        data = dict(values.get("data", {}))
        if "degraded_profiles" in data:
            data["degraded_profiles"] = tuple(data["degraded_profiles"])
        merged = {**values, "data": data}
        return cls(**{name: kind(**merged.get(name, {})) for name, kind in sections.items()})
