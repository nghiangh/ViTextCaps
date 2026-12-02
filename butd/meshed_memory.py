"""M² captioner following Cornia et al. (CVPR 2020)."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .data import PAD, REGION_DIM
from .transformer import RegionTransformer, sinusoidal_positions


class MemoryAttention(nn.Module):
    """Append learned keys and values to the projected region keys and values."""

    def __init__(self, width, heads, slots):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.slots = slots
        self.qkv = nn.Linear(width, 3 * width)
        self.projection = nn.Linear(width, width)
        self.memory_keys = nn.Parameter(torch.empty(heads, slots, self.head_dim))
        self.memory_values = nn.Parameter(torch.empty(heads, slots, self.head_dim))
        nn.init.normal_(self.memory_keys, std=1 / self.head_dim)
        nn.init.normal_(self.memory_values, std=1 / slots)

    def forward(self, regions, padding):
        batch, count, width = regions.shape
        projected = self.qkv(regions).reshape(batch, count, 3, self.heads, self.head_dim)
        queries, keys, values = projected.permute(2, 0, 3, 1, 4).unbind(0)
        memory_keys = self.memory_keys.to(keys.dtype).expand(batch, -1, -1, -1)
        memory_values = self.memory_values.to(values.dtype).expand(batch, -1, -1, -1)
        keys = torch.cat((keys, memory_keys * math.sqrt(self.head_dim)), dim=2)
        values = torch.cat((values, memory_values * math.sqrt(self.slots)), dim=2)

        allowed = F.pad(~padding, (0, self.slots), value=True)
        context = F.scaled_dot_product_attention(
            queries, keys, values, attn_mask=allowed[:, None, None, :],
        )
        return self.projection(context.transpose(1, 2).reshape(batch, count, width))


class FeedForward(nn.Module):
    def __init__(self, width, feedforward_size, dropout):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(width, feedforward_size), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(feedforward_size, width), nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, hidden):
        return self.norm(hidden + self.layers(hidden))


class MemoryEncoderLayer(nn.Module):
    def __init__(self, width, heads, memory_slots, feedforward_size, dropout):
        super().__init__()
        self.attention = MemoryAttention(width, heads, memory_slots)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(width)
        self.feedforward = FeedForward(width, feedforward_size, dropout)

    def forward(self, hidden, padding):
        attended = self.attention(hidden, padding)
        return self.feedforward(self.norm(hidden + self.dropout(attended)))


class MeshedDecoderLayer(nn.Module):
    def __init__(self, width, heads, levels, feedforward_size, dropout):
        super().__init__()
        self.self_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.cross_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.gates = nn.ModuleList(nn.Linear(2 * width, width) for _ in range(levels))
        self.self_norm = nn.LayerNorm(width)
        self.cross_norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)
        self.feedforward = FeedForward(width, feedforward_size, dropout)
        self.mesh_scale = 1 / math.sqrt(levels)

    def forward(self, hidden, memory, causal, token_padding, memory_padding):
        attended, _ = self.self_attention(
            hidden, hidden, hidden, attn_mask=causal, key_padding_mask=token_padding,
            need_weights=False, is_causal=True,
        )
        text = self.self_norm(hidden + self.dropout(attended))
        connections = []
        for gate, level in zip(self.gates, memory.unbind(dim=1)):
            context, _ = self.cross_attention(
                text, level, level, key_padding_mask=memory_padding, need_weights=False,
            )
            connection = self.cross_norm(text + self.dropout(context))
            weight = gate(torch.cat((text, connection), dim=-1)).sigmoid()
            connections.append(weight * connection)
        hidden = self.feedforward(torch.stack(connections).sum(dim=0) * self.mesh_scale)
        if token_padding is not None:
            hidden = hidden.masked_fill(token_padding[..., None], 0)
        return hidden


class MeshedMemoryCaptioner(RegionTransformer):
    def __init__(self, vocab_size, d_model, heads, encoder_layers, decoder_layers,
                 feedforward_size, dropout, memory_slots):
        super().__init__()
        self.region_projection = nn.Sequential(
            nn.Linear(REGION_DIM, d_model), nn.ReLU(), nn.Dropout(dropout), nn.LayerNorm(d_model),
        )
        self.encoder = nn.ModuleList(
            MemoryEncoderLayer(d_model, heads, memory_slots, feedforward_size, dropout)
            for _ in range(encoder_layers)
        )
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.decoder = nn.ModuleList(
            MeshedDecoderLayer(d_model, heads, encoder_layers, feedforward_size, dropout)
            for _ in range(decoder_layers)
        )
        self.output = nn.Linear(d_model, vocab_size, bias=False)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def encode(self, regions, padding):
        hidden = self.region_projection(regions)
        levels = []
        for layer in self.encoder:
            hidden = layer(hidden, padding)
            levels.append(hidden)
        return torch.stack(levels, dim=1)

    def decode(self, tokens, memory, memory_padding, token_padding=None):
        hidden = self.embedding(tokens)
        positions = torch.arange(1, tokens.shape[1] + 1, device=tokens.device)
        hidden = hidden + sinusoidal_positions(positions, hidden.shape[-1]).to(hidden.dtype)
        causal = positions[:, None] < positions[None, :]
        for layer in self.decoder:
            hidden = layer(hidden, memory, causal, token_padding, memory_padding)
        return hidden
