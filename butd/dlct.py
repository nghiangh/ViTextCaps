"""Dual-Level Collaborative Transformer for region and grid captioning."""

import torch
from torch import nn
from torch.nn import functional as F

from .data import GRID_DIM, GRID_SIDE
from .object_relation import GEOMETRY_DIM, embed_box_geometry
from .transformer import TransformerCaptioner, sinusoidal_positions


def alignment_graph(region_boxes, grid_boxes, padding):
    regions, grids = region_boxes[:, :, None], grid_boxes[:, None, :]
    upper = torch.minimum(regions[..., 2:], grids[..., 2:])
    lower = torch.maximum(regions[..., :2], grids[..., :2])
    overlaps = (upper > lower).all(dim=-1) & ~padding[:, :, None]
    region_self = torch.diag_embed(~padding)
    grid_self = torch.eye(grid_boxes.shape[1], dtype=torch.bool, device=grid_boxes.device)
    grid_self = grid_self.expand(grid_boxes.shape[0], -1, -1)
    return torch.cat((
        torch.cat((region_self, overlaps), dim=2),
        torch.cat((overlaps.transpose(1, 2), grid_self), dim=2),
    ), dim=1)


def relative_positions(boxes):
    lower, upper = boxes.split(2, dim=-1)
    centers = (lower + upper) * 0.5
    sizes = (upper - lower).clamp_min(1e-6)
    offsets = (centers[:, :, None] - centers[:, None, :]).abs() / sizes[:, :, None]
    log_sizes = sizes.log()
    ratios = log_sizes[:, :, None] - log_sizes[:, None, :]
    return embed_box_geometry(torch.cat((offsets.clamp_min(1e-3).log(), ratios), dim=-1))


class ComprehensiveRelationAttention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.query = nn.Linear(width, width)
        self.keys_values = nn.Linear(width, 2 * width)
        self.output = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(width)

    def forward(self, hidden, positions, bias, allowed=None, source=None, source_positions=None):
        batch, count, width = hidden.shape
        if source is None:
            source, source_positions = hidden, positions
        query = self.query(hidden)
        key, value = self.keys_values(source).chunk(2, dim=-1)
        if allowed is not None:
            bias = bias.masked_fill(~allowed[:, None], -torch.inf)
        # The grid-to-grid slice can start at an unaligned address for CUDA SDPA.
        bias = bias.to(query.dtype).contiguous()
        context = F.scaled_dot_product_attention(
            self.split_heads(query + positions.to(query.dtype)),
            self.split_heads(key + source_positions.to(key.dtype)),
            self.split_heads(value), attn_mask=bias,
            dropout_p=self.dropout.p if self.training else 0.0,
        )
        context = context.transpose(1, 2).reshape(batch, count, width)
        return self.norm(hidden + self.dropout(self.output(context)))

    def split_heads(self, tensor):
        return tensor.unflatten(-1, (self.heads, self.head_width)).transpose(1, 2)


class FeedForward(nn.Module):
    def __init__(self, width, feedforward_size, dropout):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(width, feedforward_size), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(feedforward_size, width), nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, hidden):
        return self.norm(hidden + self.network(hidden))


class CollaborativeLayer(nn.Module):
    def __init__(self, width, heads, feedforward_size, dropout):
        super().__init__()
        self.region_attention = ComprehensiveRelationAttention(width, heads, dropout)
        self.grid_attention = ComprehensiveRelationAttention(width, heads, dropout)
        self.region_cross_attention = ComprehensiveRelationAttention(width, heads, dropout)
        self.grid_cross_attention = ComprehensiveRelationAttention(width, heads, dropout)
        self.region_feedforward = FeedForward(width, feedforward_size, dropout)
        self.grid_feedforward = FeedForward(width, feedforward_size, dropout)
        self.region_fusion = FeedForward(width, feedforward_size, dropout)
        self.grid_fusion = FeedForward(width, feedforward_size, dropout)

    def forward(self, hidden, positions, bias, region_allowed, graph):
        count = region_allowed.shape[-1]
        region_positions, grid_positions = positions[:, :count], positions[:, count:]
        regions = self.region_feedforward(self.region_attention(
            hidden[:, :count], region_positions, bias[:, :, :count, :count], region_allowed,
        ))
        grids = self.grid_feedforward(self.grid_attention(
            hidden[:, count:], grid_positions, bias[:, :, count:, count:],
        ))
        source = torch.cat((regions, grids), dim=1)
        regions = self.region_cross_attention(
            regions, region_positions, bias[:, :, :count, :], graph[:, :count],
            source, positions,
        )
        grids = self.grid_cross_attention(
            grids, grid_positions, bias[:, :, count:, :], graph[:, count:],
            source, positions,
        )
        return torch.cat((self.region_fusion(regions), self.grid_fusion(grids)), dim=1)


class CollaborativeEncoder(nn.Module):
    def __init__(self, width, heads, feedforward_size, dropout, depth):
        super().__init__()
        self.grid_projection = nn.Sequential(nn.Linear(GRID_DIM, width), nn.LayerNorm(width))
        self.region_positions = nn.Linear(4, width)
        self.geometry = nn.Linear(GEOMETRY_DIM, heads)
        cells = torch.arange(GRID_SIDE ** 2)
        axis_width = (width + 1) // 2
        grid_positions = torch.cat((
            sinusoidal_positions(cells // GRID_SIDE, axis_width),
            sinusoidal_positions(cells % GRID_SIDE, axis_width),
        ), dim=-1)[:, :width]
        self.register_buffer("grid_positions", grid_positions, persistent=False)
        self.layers = nn.ModuleList(
            CollaborativeLayer(width, heads, feedforward_size, dropout) for _ in range(depth)
        )

    def forward(self, regions, padding, region_boxes, grids, grid_boxes):
        hidden = torch.cat((regions, self.grid_projection(grids)), dim=1)
        grid_positions = self.grid_positions.expand(grids.shape[0], -1, -1)
        positions = torch.cat((self.region_positions(region_boxes), grid_positions), dim=1)
        relations = relative_positions(torch.cat((region_boxes, grid_boxes), dim=1))
        bias = self.geometry(relations).float().relu().clamp_min(1e-6).log()
        bias = bias.permute(0, 3, 1, 2).contiguous()
        graph = alignment_graph(region_boxes, grid_boxes, padding)
        region_allowed = ~padding[:, None, :]
        for layer in self.layers:
            hidden = layer(hidden, positions, bias, region_allowed, graph)
        return hidden


class DLCTCaptioner(TransformerCaptioner):
    @staticmethod
    def build_encoder(layer_args, depth):
        return CollaborativeEncoder(
            layer_args["d_model"], layer_args["nhead"], layer_args["dim_feedforward"],
            layer_args["dropout"], depth,
        )

    def encode(self, regions, padding, region_boxes, grids, grid_boxes):
        return self.encoder(self.region_projection(regions), padding, region_boxes, grids, grid_boxes)

    def encode_for_caption(self, regions, padding, region_boxes, grids, grid_boxes):
        memory = self.encode(regions, padding, region_boxes, grids, grid_boxes)
        grid_padding = padding.new_zeros(grids.shape[:2])
        return memory, torch.cat((padding, grid_padding), dim=1)
