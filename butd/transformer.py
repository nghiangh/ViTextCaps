"""Transformer encoder-decoder for region-based image captioning."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .data import PAD, REGION_DIM
from .decoding import DEFAULT_LENGTH_PENALTY, DEFAULT_MIN_WORDS, beam_search


def sinusoidal_positions(positions, width):
    frequencies = torch.arange(0, width, 2, device=positions.device, dtype=torch.float32)
    frequencies = (frequencies * (-math.log(10000.0) / width)).exp()
    angles = positions[:, None] * frequencies
    return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)[:, :width]


class RegionTransformer(nn.Module):
    """Shared training and decoding for Transformer-based captioners."""

    def encode_for_caption(self, regions, padding, *encoder_inputs):
        return self.encode(regions, padding, *encoder_inputs), padding

    def loss(self, regions, mask, image_index, tokens, *encoder_inputs):
        memory, padding = self.encode_for_caption(regions, ~mask, *encoder_inputs)
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
        hidden = self.decode(inputs, memory[image_index], padding[image_index], inputs == PAD)
        valid = targets != PAD
        return F.cross_entropy(self.output(hidden[valid]), targets[valid])

    @torch.inference_mode()
    def generate(self, regions, mask, beam_size, max_words, min_words=DEFAULT_MIN_WORDS,
                 length_penalty=DEFAULT_LENGTH_PENALTY, *encoder_inputs):
        memory, padding = self.encode_for_caption(regions, ~mask, *encoder_inputs)
        memory = memory.repeat_interleave(beam_size, dim=0)
        padding = padding.repeat_interleave(beam_size, dim=0)

        def step(prefixes, state):
            hidden = self.decode(prefixes, memory, padding)
            return self.output(hidden[:, -1]), state

        return beam_search(regions, self.output.out_features, step, (),
                           beam_size, max_words, min_words, length_penalty)


class TransformerCaptioner(RegionTransformer):
    def __init__(self, vocab_size, d_model, heads, encoder_layers, decoder_layers,
                 feedforward_size, dropout):
        super().__init__()
        layer_args = dict(d_model=d_model, nhead=heads, dim_feedforward=feedforward_size,
                          dropout=dropout, batch_first=True, norm_first=True)
        self.region_projection = self.build_projection(d_model, dropout)
        self.encoder = self.build_encoder(layer_args, encoder_layers)
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.embedding_dropout = nn.Dropout(dropout)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(**layer_args), decoder_layers, norm=nn.LayerNorm(d_model)
        )
        self.output = nn.Linear(d_model, vocab_size)

        # Initialize cloned layers independently.
        for parameter in self.parameters():
            if parameter.ndim > 1:
                nn.init.xavier_uniform_(parameter)
        with torch.no_grad():
            self.embedding.weight[PAD].zero_()

    @staticmethod
    def build_projection(d_model, dropout):
        return nn.Sequential(nn.Linear(REGION_DIM, d_model), nn.LayerNorm(d_model))

    @staticmethod
    def build_encoder(layer_args, depth):
        return nn.TransformerEncoder(
            nn.TransformerEncoderLayer(**layer_args), depth,
            norm=nn.LayerNorm(layer_args["d_model"]), enable_nested_tensor=False,
        )

    def encode(self, regions, padding):
        return self.encoder(self.region_projection(regions), src_key_padding_mask=padding)

    def decode(self, tokens, memory, memory_padding, token_padding=None):
        hidden = self.embedding(tokens)
        width = hidden.shape[-1]
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        position_encoding = sinusoidal_positions(positions, width).to(hidden.dtype)
        hidden = self.embedding_dropout(hidden * math.sqrt(width) + position_encoding)
        causal = positions[:, None] < positions[None, :]
        return self.decoder(
            hidden, memory, tgt_mask=causal, tgt_is_causal=True,
            tgt_key_padding_mask=token_padding, memory_key_padding_mask=memory_padding,
        )
