"""Attention on Attention for image captioning (Huang et al., ICCV 2019)."""

import torch
from torch import nn
from torch.nn import functional as F

from .data import PAD, REGION_DIM
from .recurrent import RecurrentCaptioner


class AttentionOnAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.projection = nn.Linear(2 * width, 2 * width)

    def forward(self, query, attended):
        # GLU multiplies the information vector by the sigmoid gate.
        return F.glu(self.projection(torch.cat((query, attended), dim=-1)), dim=-1)


def split_heads(states, heads):
    return states.unflatten(-1, (heads, -1)).transpose(1, 2)


class AoARefinerLayer(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.aoa = AttentionOnAttention(width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, regions, mask):
        normalized = self.norm(regions)
        queries, keys, values = (
            split_heads(state, self.heads) for state in self.qkv(normalized).chunk(3, dim=-1)
        )
        attended = F.scaled_dot_product_attention(
            queries, keys, values, attn_mask=mask[:, None, None, :],
            dropout_p=self.dropout.p if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).flatten(2)
        return regions + self.dropout(self.aoa(normalized, attended))


class AoACaptioner(RecurrentCaptioner):
    def __init__(self, vocab_size, d_model, heads, refiner_layers, dropout):
        super().__init__()
        self.width = d_model
        self.heads = heads
        self.dropout = nn.Dropout(dropout)
        self.region_projection = nn.Sequential(nn.Linear(REGION_DIM, d_model), nn.ReLU(), self.dropout)
        self.refiner = nn.ModuleList(
            AoARefinerLayer(d_model, heads, dropout) for _ in range(refiner_layers)
        )
        self.refiner_norm = nn.LayerNorm(d_model)
        self.embedding = nn.Sequential(
            nn.Embedding(vocab_size, d_model, padding_idx=PAD), nn.ReLU(), self.dropout,
        )
        self.attention_lstm = nn.LSTMCell(2 * d_model, d_model)
        self.region_kv = nn.Linear(d_model, 2 * d_model)
        self.query = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model))
        self.decoder_aoa = AttentionOnAttention(d_model)
        self.output = nn.Linear(d_model, vocab_size)

    def encode(self, regions, mask):
        hidden = self.region_projection(regions)
        for layer in self.refiner:
            hidden = layer(hidden, mask)
        hidden = self.refiner_norm(hidden)
        mean = hidden.masked_fill(~mask[..., None], 0).sum(dim=1) / mask.sum(dim=1, keepdim=True)
        keys, values = (split_heads(state, self.heads) for state in self.region_kv(hidden).chunk(2, dim=-1))
        return mean, keys, values, mask

    def initial_state(self, regions, count):
        zero = regions.new_zeros(count, self.width)
        return zero, zero, zero

    def step(self, word_embedding, state, visual):
        mean, keys, values, mask = visual
        hidden, cell, previous_context = state
        inputs = torch.cat((word_embedding, mean + self.dropout(previous_context)), dim=-1)
        hidden, cell = self.attention_lstm(inputs, (hidden, cell))
        query = split_heads(self.query(hidden)[:, None], self.heads)
        attended = F.scaled_dot_product_attention(
            query, keys, values, attn_mask=mask[:, None, None, :],
            dropout_p=self.dropout.p if self.training else 0.0,
        ).flatten(1)
        context = self.decoder_aoa(hidden, attended)
        return hidden, cell, context

    def prediction_state(self, state):
        return self.dropout(state[2])
