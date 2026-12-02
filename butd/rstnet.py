"""Relationship-Sensitive Transformer for ViTextCaps."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .data import GRID_DIM, PAD
from .object_relation import RelationEncoderLayer, relative_box_geometry
from .transformer import TransformerCaptioner, sinusoidal_positions


class GridEncoderLayer(RelationEncoderLayer):
    def __init__(self, width, heads, feedforward_size, dropout):
        super().__init__(width, heads, feedforward_size, dropout)
        self.geometry = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, heads))

    def geometry_bias(self, relations):
        return self.geometry(relations).relu()


class GridEncoder(nn.Module):
    def __init__(self, width, heads, feedforward_size, dropout, depth):
        super().__init__()
        self.layers = nn.ModuleList(
            GridEncoderLayer(width, heads, feedforward_size, dropout) for _ in range(depth)
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, grid, boxes, padding):
        # RSTNet defines the size ratios in query-over-key order.
        offsets, ratios = relative_box_geometry(boxes).split(2, dim=-1)
        relations = torch.cat((offsets, -ratios), dim=-1)
        for layer in self.layers:
            grid = layer(grid, relations, padding)
        return self.norm(grid)


class CaptionLanguageModel(nn.Module):
    """Causal language features pretrained on the ViTextCaps training captions."""

    def __init__(self, vocab_size, width, heads, feedforward_size, dropout, depth):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, width, padding_idx=PAD)
        nn.init.normal_(self.embedding.weight, std=0.02)
        with torch.no_grad():
            self.embedding.weight[PAD].zero_()
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, heads, feedforward_size, dropout,
                                       batch_first=True, norm_first=True),
            depth, norm=nn.LayerNorm(width), enable_nested_tensor=False,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens):
        width = self.embedding.embedding_dim
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        hidden = self.embedding(tokens) * math.sqrt(width)
        hidden = self.dropout(hidden + sinusoidal_positions(positions, width).to(hidden.dtype))
        causal = positions[:, None] < positions[None, :]
        return self.encoder(hidden, mask=causal, src_key_padding_mask=tokens == PAD, is_causal=True)

    def loss(self, tokens):
        targets = tokens[:, 1:]
        valid = targets != PAD
        states = self(tokens[:, :-1])
        return F.cross_entropy(F.linear(states[valid], self.embedding.weight), targets[valid])


class AdaptiveAttention(nn.Module):
    """Attend to the image grid and the current causal language state together."""

    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.projection = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)

    def split_heads(self, tensor):
        return tensor.unflatten(-1, (self.heads, self.head_width)).transpose(1, 2)

    def forward(self, hidden, grid, language, padding):
        queries = self.split_heads(self.query(hidden)) / math.sqrt(self.head_width)
        grid_keys = self.split_heads(self.key(grid))
        language_keys = self.split_heads(self.key(language))
        visual_scores = queries @ grid_keys.transpose(-1, -2)
        visual_scores = visual_scores.masked_fill(padding[:, None, None, :], -torch.inf)
        language_scores = (queries * language_keys).sum(dim=-1, keepdim=True)
        weights = self.dropout(torch.cat((visual_scores, language_scores), dim=-1).softmax(-1))
        attended = weights[..., :-1] @ self.split_heads(self.value(grid))
        attended = attended + weights[..., -1:] * self.split_heads(self.value(language))
        return self.projection(attended.transpose(1, 2).flatten(2))


class RSTNetCaptioner(TransformerCaptioner):
    def __init__(self, vocab_size, d_model, heads, encoder_layers, decoder_layers,
                 feedforward_size, dropout, language_layers):
        super().__init__(vocab_size, d_model, heads, encoder_layers, decoder_layers,
                         feedforward_size, dropout)
        self.language = CaptionLanguageModel(
            vocab_size, d_model, heads, feedforward_size, dropout, language_layers,
        )
        self.adaptive_attention = AdaptiveAttention(d_model, heads, dropout)
        self.adaptive_norm = nn.LayerNorm(d_model)
        self.language.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        self.language.eval()
        return self

    @staticmethod
    def build_projection(d_model, dropout):
        return nn.Sequential(nn.Linear(GRID_DIM, d_model), nn.ReLU(), nn.Dropout(dropout),
                             nn.LayerNorm(d_model))

    @staticmethod
    def build_encoder(layer_args, depth):
        return GridEncoder(
            layer_args["d_model"], layer_args["nhead"], layer_args["dim_feedforward"],
            layer_args["dropout"], depth,
        )

    def encode(self, grids, padding, boxes):
        return self.encoder(self.region_projection(grids), boxes, padding)

    def decode(self, tokens, memory, memory_padding, token_padding=None):
        hidden = super().decode(tokens, memory, memory_padding, token_padding)
        language = self.language(tokens)
        adapted = self.adaptive_attention(hidden, memory, language, memory_padding)
        return self.adaptive_norm(hidden + adapted)
