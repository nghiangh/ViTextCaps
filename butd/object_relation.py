"""Object-Relation Transformer following Herdade et al. (NeurIPS 2019)."""

import torch
from torch import nn
from torch.nn import functional as F

from .transformer import TransformerCaptioner


GEOMETRY_DIM = 64


def relative_box_geometry(boxes):
    """Compute pairwise log offsets and size ratios from XYXY boxes."""
    lower, upper = boxes.split(2, dim=-1)
    centers = (lower + upper) * 0.5
    sizes = upper - lower + 1
    offsets = (centers[:, :, None] - centers[:, None, :]).abs() / sizes[:, :, None]
    log_sizes = sizes.log()
    ratios = log_sizes[:, None, :] - log_sizes[:, :, None]
    return torch.cat((offsets.clamp_min(1e-3).log(), ratios), dim=-1)


def box_relations(boxes):
    return embed_box_geometry(relative_box_geometry(boxes))


def embed_box_geometry(relative):
    bands = torch.arange(GEOMETRY_DIM // 8, device=relative.device, dtype=relative.dtype)
    scales = 100 * (1000 ** (-bands / len(bands)))
    angles = (relative[..., None] * scales).flatten(-2)
    return torch.cat((angles.sin(), angles.cos()), dim=-1)


class RelationEncoderLayer(nn.Module):
    def __init__(self, width, heads, feedforward_size, dropout):
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.qkv = nn.Linear(width, 3 * width)
        self.geometry = nn.Linear(GEOMETRY_DIM, heads)
        self.attention_output = nn.Linear(width, width)
        self.attention_norm = nn.LayerNorm(width)
        self.feedforward_norm = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(
            nn.Linear(width, feedforward_size), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(feedforward_size, width),
        )
        self.dropout = nn.Dropout(dropout)

    def geometry_bias(self, relations):
        # Adding the log prior multiplies the unnormalized appearance attention by geometry.
        return self.geometry(relations).relu().clamp_min(1e-6).log()

    def forward(self, hidden, relations, padding):
        batch, count, width = hidden.shape
        projected = self.qkv(self.attention_norm(hidden))
        projected = projected.reshape(batch, count, 3, self.heads, self.head_width)
        queries, keys, values = projected.permute(2, 0, 3, 1, 4).unbind(0)

        bias = self.geometry_bias(relations)
        bias = bias.permute(0, 3, 1, 2).contiguous()
        bias = bias.masked_fill(padding[:, None, None, :], -torch.inf)
        context = F.scaled_dot_product_attention(
            queries, keys, values, attn_mask=bias,
            dropout_p=self.dropout.p if self.training else 0.0,
        )
        context = context.transpose(1, 2).reshape(batch, count, width)
        hidden = hidden + self.dropout(self.attention_output(context))
        return hidden + self.dropout(self.feedforward(self.feedforward_norm(hidden)))


class RelationEncoder(nn.Module):
    def __init__(self, width, heads, feedforward_size, dropout, depth):
        super().__init__()
        self.layers = nn.ModuleList(
            RelationEncoderLayer(width, heads, feedforward_size, dropout) for _ in range(depth)
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, hidden, boxes, padding):
        relations = box_relations(boxes)
        for layer in self.layers:
            hidden = layer(hidden, relations, padding)
        return self.norm(hidden)


class ObjectRelationCaptioner(TransformerCaptioner):
    @staticmethod
    def build_encoder(layer_args, depth):
        return RelationEncoder(
            layer_args["d_model"], layer_args["nhead"], layer_args["dim_feedforward"],
            layer_args["dropout"], depth,
        )

    def encode(self, regions, padding, boxes):
        return self.encoder(self.region_projection(regions), boxes, padding)
