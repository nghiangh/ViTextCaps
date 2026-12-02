"""Dual Information Flow Network with grid and semantic segmentation inputs."""

import torch
from torch import nn

from .data import GRID_DIM
from .transformer import TransformerCaptioner


def visual_projection(input_size, width, dropout):
    return nn.Sequential(
        nn.Linear(input_size, width), nn.ReLU(), nn.Dropout(dropout), nn.LayerNorm(width),
    )


def feedforward(width, feedforward_size, dropout):
    return nn.Sequential(
        nn.Linear(width, feedforward_size), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(feedforward_size, width), nn.Dropout(dropout),
    )


class IterativeIndependentLayerNorm(nn.Module):
    """Share attention and feed-forward weights, with separate stream norms."""

    def __init__(self, width, heads, feedforward_size, dropout, iterations):
        super().__init__()
        self.iterations = iterations
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.shared_norm = nn.LayerNorm(width)
        self.attention_norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(2))
        self.feedforward_norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(2))
        self.feedforward = feedforward(width, feedforward_size, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, visual, semantic, padding):
        streams = torch.cat((visual, semantic), dim=0)
        stream_padding = padding.repeat(2, 1)
        for _ in range(self.iterations):
            attended, _ = self.attention(
                streams, streams, streams, key_padding_mask=stream_padding, need_weights=False,
            )
            shared = self.shared_norm(streams + self.dropout(attended))
            attended = torch.cat([
                norm(stream) for norm, stream in zip(self.attention_norms, (streams + shared).chunk(2))
            ], dim=0)
            transformed = attended + self.feedforward(attended)
            streams = torch.cat([
                norm(stream) for norm, stream in zip(self.feedforward_norms, transformed.chunk(2))
            ], dim=0)
        return streams.chunk(2)


class DIFEncoderLayer(nn.Module):
    def __init__(self, width, heads, feedforward_size, dropout):
        super().__init__()
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.attention_norm = nn.LayerNorm(width)
        self.skip_norm = nn.LayerNorm(width)
        self.feedforward = feedforward(width, feedforward_size, dropout)
        self.output_norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden, padding):
        attended, _ = self.attention(
            hidden, hidden, hidden, key_padding_mask=padding, need_weights=False,
        )
        hidden = self.skip_norm(hidden + self.attention_norm(hidden + self.dropout(attended)))
        return self.output_norm(hidden + self.feedforward(hidden))


class DIFEncoder(nn.Module):
    def __init__(self, width, heads, depth, feedforward_size, dropout, segmentation_dim,
                 fusion_layers, fusion_iterations):
        super().__init__()
        self.segmentation_projection = visual_projection(segmentation_dim, width, dropout)
        self.fusion = nn.ModuleList(
            IterativeIndependentLayerNorm(width, heads, feedforward_size, dropout, fusion_iterations)
            for _ in range(fusion_layers)
        )
        self.layers = nn.ModuleList(
            DIFEncoderLayer(width, heads, feedforward_size, dropout)
            for _ in range(depth - fusion_layers)
        )

    def forward(self, visual, segmentation, padding):
        semantic = self.segmentation_projection(segmentation)
        for layer in self.fusion:
            visual, semantic = layer(visual, semantic, padding)
        hidden = shortcut = visual + semantic
        for layer in self.layers:
            hidden = layer(hidden, padding)
        return hidden + shortcut if self.layers else shortcut


class DIFNetCaptioner(TransformerCaptioner):
    def __init__(self, vocab_size, d_model, heads, encoder_layers, decoder_layers,
                 feedforward_size, dropout, segmentation_dim, fusion_layers=1, fusion_iterations=2):
        if not 1 <= fusion_layers <= encoder_layers:
            raise ValueError("DIFNet fusion layers must be between 1 and the encoder depth")
        if fusion_iterations < 1:
            raise ValueError("DIFNet requires at least one fusion iteration")
        self.segmentation_dim = segmentation_dim
        self.fusion_layers = fusion_layers
        self.fusion_iterations = fusion_iterations
        super().__init__(vocab_size, d_model, heads, encoder_layers, decoder_layers,
                         feedforward_size, dropout)

    @staticmethod
    def build_projection(d_model, dropout):
        return visual_projection(GRID_DIM, d_model, dropout)

    def build_encoder(self, layer_args, depth):
        return DIFEncoder(
            layer_args["d_model"], layer_args["nhead"], depth, layer_args["dim_feedforward"],
            layer_args["dropout"], self.segmentation_dim, self.fusion_layers, self.fusion_iterations,
        )

    def encode(self, grids, padding, segmentation):
        return self.encoder(self.region_projection(grids), segmentation, padding)
