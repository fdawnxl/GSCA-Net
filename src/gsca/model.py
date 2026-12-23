import torch
from torch import nn

from .config import ModelConfig
from .decoder import HullDecoder
from .encoder import GaussianEncoder


class GSCANet(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.encoder = GaussianEncoder(config)
        self.decoder = HullDecoder(config)

    def forward(self, cloud: dict[str, torch.Tensor], budget: int | None = None) -> dict[str, torch.Tensor]:
        fine, coarse, owner = self.encoder(cloud)
        return self.decoder(fine, coarse, owner, budget)
