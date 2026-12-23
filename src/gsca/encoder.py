from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .config import ModelConfig
from .geometry import gather, quat_to_matrix, upper_triangle

FEATURE_DIM = 22
MAHALANOBIS_EPS = 1e-5


@dataclass
class TokenSet:
    features: torch.Tensor
    means: torch.Tensor
    covariances: torch.Tensor
    opacities: torch.Tensor


def mlp(inputs: int, hidden: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, outputs))


def gaussian_features(
    cloud: dict[str, torch.Tensor], config: ModelConfig
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rotation = quat_to_matrix(cloud["quats"])
    scales = cloud["scales"].clamp_min(1e-6)
    covariance = rotation @ torch.diag_embed(scales**2) @ rotation.transpose(-1, -2)
    shape = covariance / covariance.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None]
    normal = gather(rotation.transpose(-1, -2).flatten(0, 1), scales.flatten(0, 1).argmin(-1, keepdim=True))
    normal = normal[:, 0].unflatten(0, scales.shape[:2])
    # n n^T instead of n: the sign of a gaussian's normal axis is arbitrary
    normal_outer = normal[..., None] * normal[..., None, :]
    geometry = torch.cat(
        [scales.log().sort(dim=-1, descending=True)[0], upper_triangle(shape), upper_triangle(normal_outer)], dim=-1
    )
    opacity = cloud["opacities"][..., None]
    if not config.use_covariance:
        geometry = torch.zeros_like(geometry)
        covariance = torch.zeros_like(covariance)
        normal = torch.zeros_like(normal)
    if not config.use_opacity:
        opacity = torch.ones_like(opacity)
    features = torch.cat([cloud["means"], geometry, opacity, cloud["colors"]], dim=-1)
    return features, covariance, normal


class LocalAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        self.relative = mlp(4, dim // 4, heads)
        self.penalty = nn.Parameter(torch.zeros(heads))
        self.ffn = nn.Sequential(nn.LayerNorm(dim), mlp(dim, dim * 4, dim))

    def forward(
        self, x: torch.Tensor, index: torch.Tensor, relation: torch.Tensor, distance: torch.Tensor
    ) -> torch.Tensor:
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=-1)
        q = q.unflatten(-1, (self.heads, -1))
        k = gather(k, index).unflatten(-1, (self.heads, -1))
        v = gather(v, index).unflatten(-1, (self.heads, -1))
        logits = torch.einsum("bnhd,bnkhd->bnkh", q, k) / q.shape[-1] ** 0.5
        logits = logits + self.relative(relation) - F.softplus(self.penalty) * distance[..., None]
        mixed = torch.einsum("bnkh,bnkhd->bnhd", logits.softmax(dim=2), v)
        x = x + self.out(mixed.flatten(-2))
        return x + self.ffn(x)


def neighborhood(
    means: torch.Tensor, covariances: torch.Tensor, normals: torch.Tensor, count: int, use_covariance: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        index = torch.cdist(means, means).topk(min(count, means.shape[1]), largest=False)[1]
        offset = gather(means, index) - means[:, :, None]
        alignment = (gather(normals, index) * normals[:, :, None]).sum(-1, keepdim=True).abs()
        relation = torch.cat([offset, alignment], dim=-1)
        if not use_covariance:
            return index, relation, torch.zeros_like(offset[..., 0])
        combined = covariances[:, :, None] + gather(covariances, index)
        combined = combined + MAHALANOBIS_EPS * torch.eye(3, device=means.device)
        solved = torch.linalg.solve(combined, offset[..., None])[..., 0]
        # log keeps the bias bounded: flat gaussians otherwise give arbitrarily large distances
        return index, relation, torch.log1p((offset * solved).sum(-1).clamp_min(0.0))


@torch.no_grad()
def weighted_farthest_points(means: torch.Tensor, weights: torch.Tensor, count: int) -> torch.Tensor:
    batch = torch.arange(len(means), device=means.device)
    distance = torch.full(weights.shape, float("inf"), device=means.device)
    current = weights.argmax(dim=1)
    picks = []
    for _ in range(min(count, means.shape[1])):
        picks.append(current)
        distance = torch.minimum(distance, (means - means[batch, current][:, None]).square().sum(-1))
        current = (distance * weights).argmax(dim=1)
    return torch.stack(picks, dim=1)


class MomentPooling(nn.Module):
    def __init__(self, dim: int, count: int):
        super().__init__()
        self.count = count
        self.score = nn.Linear(dim, 1)
        self.project = mlp(dim * 2, dim * 2, dim)

    def forward(self, tokens: TokenSet) -> tuple[TokenSet, torch.Tensor]:
        picks = weighted_farthest_points(tokens.means, tokens.opacities.clamp_min(1e-3), self.count)
        anchors = gather(tokens.means, picks)
        owner = torch.cdist(tokens.means, anchors).argmin(dim=-1)
        weight = tokens.opacities.clamp_min(1e-3) * torch.exp(self.score(tokens.features)[..., 0].clamp(-8.0, 8.0))

        def total(values: torch.Tensor) -> torch.Tensor:
            flat = values.flatten(2)
            zeros = flat.new_zeros(len(flat), picks.shape[1], flat.shape[-1])
            return zeros.scatter_add(1, owner[..., None].expand_as(flat), flat).unflatten(-1, values.shape[2:])

        mass = total(weight[..., None]).clamp_min(1e-8)
        means = total(weight[..., None] * tokens.means) / mass
        delta = tokens.means - gather(means, owner)
        spread = tokens.covariances + delta[..., None] * delta[..., None, :]
        covariances = total(weight[..., None, None] * spread) / mass[..., None]
        features = total(weight[..., None] * tokens.features) / mass
        features = self.project(torch.cat([features, gather(tokens.features, picks)], dim=-1))
        opacities = total((weight * tokens.opacities)[..., None])[..., 0] / mass[..., 0]
        return TokenSet(features, means, covariances, opacities), owner


class GaussianEncoder(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.stem = mlp(FEATURE_DIM, config.dim, config.dim)
        self.local = nn.ModuleList(LocalAttention(config.dim, config.heads) for _ in range(config.local_layers))
        self.pool = MomentPooling(config.dim, config.pooled_tokens)
        self.position = mlp(9, config.dim, config.dim)
        self.globals = nn.ModuleList(
            nn.TransformerEncoderLayer(
                config.dim,
                config.heads,
                config.dim * 4,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(config.global_layers)
        )

    def forward(self, cloud: dict[str, torch.Tensor]) -> tuple[TokenSet, TokenSet, torch.Tensor]:
        config = self.config
        features, covariances, normals = gaussian_features(cloud, config)
        x = self.stem(features)
        index, relation, distance = neighborhood(
            cloud["means"], covariances, normals, config.neighbors, config.use_covariance
        )
        for layer in self.local:
            x = layer(x, index, relation, distance)
        opacities = cloud["opacities"] if config.use_opacity else torch.ones_like(cloud["opacities"])
        fine = TokenSet(x, cloud["means"], covariances, opacities)
        coarse, owner = self.pool(fine)
        placement = torch.cat([coarse.means, 10.0 * upper_triangle(coarse.covariances)], dim=-1)
        x = coarse.features + self.position(placement)
        for layer in self.globals:
            x = layer(x)
        return fine, TokenSet(x, coarse.means, coarse.covariances, coarse.opacities), owner
