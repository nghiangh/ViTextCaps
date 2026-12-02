"""Multi-Branch Distance-Sensitive Self-Attention for image captioning."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .data import GRID_DIM, GRID_SIDE
from .meshed_memory import FeedForward
from .transformer import TransformerCaptioner


def grid_distances():
    cells = torch.arange(GRID_SIDE ** 2)
    coordinates = torch.stack((cells // GRID_SIDE, cells % GRID_SIDE), dim=-1)
    return (coordinates[:, None] - coordinates[None, :]).abs().sum(dim=-1)


class DistanceSensitiveAttention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.qkv = nn.Linear(width, 3 * width)
        self.projection = nn.Linear(width, width)
        self.distance_slope = nn.Parameter(torch.ones(heads))
        self.distance_offset = nn.Parameter(torch.zeros(heads))
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(width)

    def distance_weights(self, distances):
        slope = self.distance_slope[:, None, None]
        offset = self.distance_offset[:, None, None]
        # Evaluate (1 + exp(offset)) / (1 + exp(offset - slope * distance)) in log space.
        return (F.softplus(offset) - F.softplus(offset - slope * distances)).exp()

    def forward(self, hidden, distances, padding):
        batch, count, width = hidden.shape
        qkv = self.qkv(hidden).reshape(batch, count, 3, self.heads, self.head_width)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)
        scores = (query @ key.transpose(-2, -1)).relu() / math.sqrt(self.head_width)
        scores = scores * self.distance_weights(distances).to(scores.dtype)
        scores = scores.masked_fill(padding[:, None, None], -torch.inf)
        weights = self.dropout(scores.softmax(dim=-1))
        context = (weights @ value).transpose(1, 2).reshape(batch, count, width)
        return self.norm(hidden + self.dropout(self.projection(context)))


class MultiBranchEncoderLayer(nn.Module):
    def __init__(self, width, heads, feedforward_size, dropout, branches, branch_dropout):
        super().__init__()
        self.branches = nn.ModuleList(
            DistanceSensitiveAttention(width, heads, dropout) for _ in range(branches)
        )
        self.branch_dropout = branch_dropout
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(width)
        self.feedforward = FeedForward(width, feedforward_size, dropout)

    def forward(self, hidden, distances, padding):
        # Draw one shared keep/drop decision per complete attention branch.
        scales = F.dropout(hidden.new_ones(len(self.branches)), self.branch_dropout, self.training)
        attended = torch.stack([
            scale * branch(hidden, distances, padding) for scale, branch in zip(scales, self.branches)
        ]).mean(dim=0)
        return self.feedforward(self.norm(hidden + self.dropout(attended)))


class DistanceSensitiveEncoder(nn.Module):
    def __init__(self, width, heads, depth, feedforward_size, dropout, branches, branch_dropout):
        super().__init__()
        self.register_buffer("distances", grid_distances(), persistent=False)
        self.layers = nn.ModuleList(
            MultiBranchEncoderLayer(width, heads, feedforward_size, dropout, branches, branch_dropout)
            for _ in range(depth)
        )

    def forward(self, hidden, src_key_padding_mask):
        if hidden.shape[1] != self.distances.shape[0]:
            raise ValueError(f"MDSANet expects a {GRID_SIDE}×{GRID_SIDE} visual grid")
        for layer in self.layers:
            hidden = layer(hidden, self.distances, src_key_padding_mask)
        return hidden


class MDSANetCaptioner(TransformerCaptioner):
    def __init__(self, vocab_size, d_model, heads, encoder_layers, decoder_layers,
                 feedforward_size, dropout, branches=3, branch_dropout=0.4):
        if branches < 1 or not 0 <= branch_dropout < 1:
            raise ValueError("MDSANet requires positive branches and 0 <= branch dropout < 1")
        self.branches = branches
        self.branch_dropout = branch_dropout
        super().__init__(vocab_size, d_model, heads, encoder_layers, decoder_layers,
                         feedforward_size, dropout)

    @staticmethod
    def build_projection(d_model, dropout):
        return nn.Sequential(nn.Linear(GRID_DIM, d_model), nn.ReLU(), nn.Dropout(dropout),
                             nn.LayerNorm(d_model))

    def build_encoder(self, layer_args, depth):
        return DistanceSensitiveEncoder(
            layer_args["d_model"], layer_args["nhead"], depth, layer_args["dim_feedforward"],
            layer_args["dropout"], self.branches, self.branch_dropout,
        )
