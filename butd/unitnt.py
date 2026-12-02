"""UniTNT captioning with a layout-aware OCR encoder and gated decoder fusion."""

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from .data import BOS, PAD, UNK
from .decoding import DEFAULT_LENGTH_PENALTY, DEFAULT_MIN_WORDS, beam_search
from .transformer import TransformerCaptioner, sinusoidal_positions


class OCRLayoutEncoder(nn.Module):
    def __init__(self, vocab_size, width, heads, feedforward_size, dropout, depth):
        super().__init__()
        self.words = nn.Embedding(vocab_size, width, padding_idx=PAD)
        self.bytes = nn.Embedding(257, min(width, 64), padding_idx=0)
        self.spelling = nn.Conv1d(self.bytes.embedding_dim, width, 3, padding=1)
        self.coordinates = nn.ModuleList(nn.Embedding(1001, width) for _ in range(4))
        self.layout = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        layer = nn.TransformerEncoderLayer(width, heads, feedforward_size, dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, norm=nn.LayerNorm(width),
                                             enable_nested_tensor=False)
        for parameter in self.parameters():
            if parameter.ndim > 1:
                nn.init.xavier_uniform_(parameter)
        with torch.no_grad():
            self.bytes.weight[0].zero_()
            self.words.weight[PAD].zero_()

    def forward(self, tokens, boxes, byte_ids, padding):
        batch, count, length = byte_ids.shape
        bytes_emb = self.bytes(byte_ids).reshape(batch * count, length, -1).transpose(1, 2)
        spelling = self.spelling(bytes_emb).relu().reshape(batch, count, -1, length)
        spelling = spelling.masked_fill(byte_ids[:, :, None] == 0, 0).amax(dim=-1)
        spelling = spelling.masked_fill((tokens != UNK)[..., None], 0)

        corners = boxes.clamp(0, 1)
        sizes = corners[..., 2:] - corners[..., :2]
        x0, y0, x1, y1, width, height = (
            torch.cat((corners, sizes), dim=-1).mul(1000).round().long().clamp(0, 1000).unbind(-1)
        )
        x, y, w, h = self.coordinates
        spatial = x(x0) + x(x1) + y(y0) + y(y1) + w(width) + h(height)
        hidden = self.words(tokens) + spelling + 0.1 * self.layout(spatial)
        positions = sinusoidal_positions(torch.arange(count, device=tokens.device), hidden.shape[-1])
        hidden = self.encoder(hidden + positions.to(hidden.dtype), src_key_padding_mask=padding)
        return hidden, spelling


class GatedOCRAttention(nn.Module):
    def __init__(self, visual_attention):
        super().__init__()
        width = visual_attention.embed_dim
        self.attention = copy.deepcopy(visual_attention)
        self.fusion = nn.Sequential(
            nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, width), nn.Sigmoid(),
        )
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, query, visual, ocr, ocr_padding, has_ocr):
        attended, _ = self.attention(query, ocr, ocr, key_padding_mask=ocr_padding, need_weights=False)
        attended = attended.masked_fill(~has_ocr[:, None, None], 0)
        weights = self.fusion(torch.cat((visual, attended), dim=-1))
        return visual + self.gate.tanh() * weights * attended


class UniTNTCaptioner(TransformerCaptioner):
    def __init__(self, vocab_size, d_model, heads, encoder_layers, decoder_layers,
                 feedforward_size, dropout, ocr_layers=2, max_ocr_tokens=128, ocr_loss_weight=0.05):
        super().__init__(vocab_size, d_model, heads, encoder_layers, decoder_layers,
                         feedforward_size, dropout)
        self.max_ocr_tokens = max_ocr_tokens
        self.ocr_loss_weight = ocr_loss_weight
        self.ocr_encoder = OCRLayoutEncoder(vocab_size, d_model, heads, feedforward_size, dropout, ocr_layers)
        self.ocr_fusion = nn.ModuleList(GatedOCRAttention(layer.multihead_attn) for layer in self.decoder.layers)
        self.decode_marker = nn.Parameter(torch.zeros(d_model))
        for module in (self.region_projection, self.encoder):
            module.requires_grad_(False).eval()

    def load_backbone(self, weights):
        backbone_keys = {
            name for name in self.state_dict()
            if not name.startswith(("ocr_encoder.", "ocr_fusion.")) and name != "decode_marker"
        }
        if backbone_keys != weights.keys():
            raise ValueError("The backbone must match the ViTextCaps Transformer model")
        self.load_state_dict(weights, strict=False)
        for layer, fusion in zip(self.decoder.layers, self.ocr_fusion):
            fusion.attention.load_state_dict(layer.multihead_attn.state_dict())
        self.ocr_encoder.words.load_state_dict(self.embedding.state_dict())

    def train(self, mode=True):
        super().train(mode)
        self.region_projection.eval()
        self.encoder.eval()
        return self

    def ocr_context(self, ids, boxes, byte_ids):
        padding = ids == PAD
        has_ocr = (~padding).any(dim=1)
        # Expose one dummy key inside attention for empty OCR rows, then mask their OCR contribution.
        slots = torch.arange(ids.shape[1], device=ids.device)
        attention_padding = padding & (has_ocr[:, None] | (slots != 0))
        states, spelling = self.ocr_encoder(ids, boxes, byte_ids, attention_padding)
        return ids, states, self.embedding(ids) + spelling, attention_padding, has_ocr

    def decode_with_ocr(self, tokens, memory, memory_padding, ids, ocr, ocr_prefix, ocr_padding, has_ocr):
        batch = tokens.shape[0]
        width = self.embedding.embedding_dim
        bos = self.embedding(tokens.new_full((batch, 1), BOS))
        caption = self.embedding(tokens)
        caption = torch.cat((caption[:, :1] + has_ocr[:, None, None] * self.decode_marker,
                             caption[:, 1:]), dim=1)
        hidden = torch.cat((bos, ocr_prefix, caption), dim=1) * math.sqrt(width)
        padding = torch.cat((~has_ocr[:, None], ids == PAD, tokens == PAD), dim=1)
        positions = ((~padding).long().cumsum(dim=1) - 1).clamp_min(0)
        steps = torch.arange(hidden.shape[1], device=tokens.device)
        sinusoidal = sinusoidal_positions(steps, width).to(hidden.dtype)
        hidden = self.embedding_dropout(hidden + sinusoidal[positions])
        causal = steps[:, None] < steps[None, :]
        for layer, fusion in zip(self.decoder.layers, self.ocr_fusion):
            self_context = layer._sa_block(layer.norm1(hidden), causal, padding, is_causal=True)
            # An empty OCR prefix creates padding queries before the first usable causal key.
            hidden = hidden + self_context.masked_fill(padding[..., None], 0)
            query = layer.norm2(hidden)
            visual = layer._mha_block(query, memory, None, memory_padding)
            hidden = hidden + fusion(query, visual, ocr, ocr_padding, has_ocr)
            hidden = hidden + layer._ff_block(layer.norm3(hidden))
        return self.decoder.norm(hidden)

    def loss(self, regions, mask, image_index, tokens, ids, boxes, byte_ids):
        padding = ~mask
        memory = self.encode(regions, padding)
        ocr_context = self.ocr_context(ids, boxes, byte_ids)
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
        hidden = self.decode_with_ocr(inputs, memory[image_index], padding[image_index],
                                      *(value[image_index] for value in ocr_context))
        valid = targets != PAD
        caption_loss = F.cross_entropy(self.output(hidden[:, -inputs.shape[1]:][valid]), targets[valid])
        ocr_targets = ids[image_index]
        ocr_valid = ocr_targets != PAD
        ocr_scores = self.output(hidden[:, :ids.shape[1]][ocr_valid])
        ocr_loss = F.cross_entropy(ocr_scores, ocr_targets[ocr_valid], reduction="sum")
        return caption_loss + self.ocr_loss_weight * ocr_loss / ocr_valid.sum().clamp_min(1)

    @torch.inference_mode()
    def generate(self, regions, mask, beam_size, max_words, min_words=DEFAULT_MIN_WORDS,
                 length_penalty=DEFAULT_LENGTH_PENALTY, *encoder_inputs):
        padding = ~mask
        memory = self.encode(regions, padding)
        context = tuple(value.repeat_interleave(beam_size, dim=0) for value in
                        (memory, padding, *self.ocr_context(*encoder_inputs)))

        def step(prefixes, state):
            hidden = self.decode_with_ocr(prefixes, *context)
            return self.output(hidden[:, -1]), state

        return beam_search(regions, self.output.out_features, step, (), beam_size, max_words,
                           min_words, length_penalty)
