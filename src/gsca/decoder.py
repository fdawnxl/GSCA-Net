import torch
import torch.nn.functional as F
from torch import nn

from .config import ModelConfig
from .encoder import TokenSet, mlp
from .geometry import fibonacci_directions, gather

INITIAL_EXTENT = 0.1
MIN_EXTENT = 0.01
ANCHOR_RADIUS = 0.05


def spread_points(count: int, extent: float = 0.4) -> torch.Tensor:
    """Deterministic points in a cube, ordered so that every prefix is well spread."""
    axis = torch.linspace(-extent, extent, 9)
    grid = torch.cartesian_prod(axis, axis, axis)
    picks = [len(grid) // 2]
    distance = torch.full((len(grid),), float("inf"))
    while len(picks) < count:
        distance = torch.minimum(distance, (grid - grid[picks[-1]]).square().sum(-1))
        picks.append(int(distance.argmax()))
    return grid[picks]


def hull_frame(vertices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    lo, hi = vertices.amin(dim=2), vertices.amax(dim=2)
    return (lo + hi) / 2.0, ((hi - lo) / 2.0).clamp_min(MIN_EXTENT)


class RefinementLayer(nn.Module):
    """Updates hull queries from nearby tokens, then moves the hull vertices relative to their current size."""

    def __init__(self, dim: int, heads: int, hull_vertices: int):
        super().__init__()
        self.heads = heads
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(4))
        self.shape = mlp(6 + hull_vertices * 3, dim, dim)
        self.self_attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.cross_attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.locality = nn.Parameter(torch.zeros(heads))
        self.relative = mlp(4, dim // 4, heads)
        self.ffn = mlp(dim, dim * 4, dim)
        self.update = mlp(dim, dim, 6 + hull_vertices * 3)
        nn.init.normal_(self.update[-1].weight, std=1e-3)
        nn.init.zeros_(self.update[-1].bias)

    def forward(
        self, queries: torch.Tensor, vertices: torch.Tensor, memory: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        center, extent = hull_frame(vertices)
        offsets = (vertices - center[:, :, None]) / extent[:, :, None]
        queries = queries + self.shape(torch.cat([center, extent.log(), offsets.flatten(-2)], dim=-1))
        x = self.norms[0](queries)
        queries = queries + self.self_attention(x, x, x, need_weights=False)[0]

        local = ((positions[:, None] - center[:, :, None]) / extent[:, :, None]).clamp(-8.0, 8.0)
        outside = F.relu(local.abs().amax(dim=-1, keepdim=True) - 1.0)
        bias = self.relative(torch.cat([local, outside], dim=-1)) - F.softplus(self.locality) * outside
        queries = queries + self.cross_attention(
            self.norms[1](queries),
            memory,
            memory,
            attn_mask=bias.permute(0, 3, 1, 2).flatten(0, 1),
            need_weights=False,
        )[0]
        queries = queries + self.ffn(self.norms[2](queries))

        shift, stretch, residual = self.update(self.norms[3](queries)).split([3, 3, offsets.shape[2] * 3], dim=-1)
        offsets = offsets * torch.exp(torch.tanh(stretch))[:, :, None] + torch.tanh(residual.unflatten(-1, (-1, 3)))
        center = center + torch.tanh(shift) * extent.clamp_min(INITIAL_EXTENT)
        return queries, center[:, :, None] + offsets * extent[:, :, None]


class HullDecoder(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        dim = config.dim
        self.queries = nn.Parameter(torch.randn(config.max_hulls, dim) * 0.02)
        self.references = nn.Parameter(spread_points(config.max_hulls))
        self.anchor_projection = nn.Linear(dim, dim)
        self.memory_norm = nn.LayerNorm(dim)
        self.fine_projection = mlp(dim * 2, dim, dim)
        self.fine_norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList(
            RefinementLayer(dim, config.heads, config.hull_vertices) for _ in range(config.decoder_layers)
        )
        self.query_norm = nn.LayerNorm(dim)
        self.assignment_embedding = mlp(dim, dim, dim)
        self.artifact_head = mlp(dim, dim // 2, 1)
        self.score_head = mlp(dim, dim // 2, 2)
        self.register_buffer("template", INITIAL_EXTENT * fibonacci_directions(config.hull_vertices), persistent=False)
        with torch.no_grad():
            self.score_head[-1].bias[0] = 2.0

    def forward(
        self, fine: TokenSet, coarse: TokenSet, owner: torch.Tensor, budget: int | None = None
    ) -> dict[str, torch.Tensor]:
        limit = len(self.queries)
        budget = limit if budget is None else budget
        if not 1 <= budget <= limit:
            raise ValueError(f"hull budget must be in [1, {limit}], got {budget}")
        memory = self.memory_norm(coarse.features)
        fine_features = self.fine_norm(
            self.fine_projection(torch.cat([fine.features, gather(coarse.features, owner)], dim=-1))
        )
        # anchors come from learned positions pulled onto the object: sampled anchors shift with every token draw,
        # which kept hull slots from settling on consistent parts
        references = self.references[:budget].expand(len(memory), -1, -1)
        nearby = (-torch.cdist(references, coarse.means).square() / (2 * ANCHOR_RADIUS**2)).softmax(dim=-1)
        queries = self.queries[:budget] + self.anchor_projection(nearby @ memory)
        vertices = (nearby @ coarse.means)[:, :, None] + self.template
        steps = []
        for layer in self.layers:
            queries, vertices = layer(queries, vertices, memory, coarse.means)
            steps.append((vertices, self.score_head(self.query_norm(queries))[..., 0]))

        queries = self.query_norm(queries)
        existence, confidence = self.score_head(queries).unbind(-1)
        assignment = fine_features @ self.assignment_embedding(queries).transpose(1, 2) / queries.shape[-1] ** 0.5
        return {
            "vertices": vertices,
            "layer_vertices": torch.stack([step[0] for step in steps[:-1]], dim=1),
            "layer_existence_logits": torch.stack([step[1] for step in steps[:-1]], dim=1),
            "existence_logits": existence,
            "confidence_logits": confidence,
            "surface_logits": self.artifact_head(fine_features)[..., 0],
            "assignment_logits": assignment,
        }
