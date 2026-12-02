"""M4C-Captioner with causal multimodal attention and an OCR pointer."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .data import PAD, REGION_DIM, SPECIAL_TOKENS
from .decoding import DEFAULT_LENGTH_PENALTY, DEFAULT_MIN_WORDS, beam_search
from .m4c_data import OCR_FEATURE_DIM
from .ocr import copy_loss, spelling_features
from .transformer import sinusoidal_positions


class M4CCaptioner(nn.Module):
    def __init__(self, vocab_size, d_model, heads, multimodal_layers, feedforward_size,
                 dropout, max_ocr_tokens=50):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_ocr_tokens = max_ocr_tokens
        self.region_projection = nn.Sequential(nn.Linear(REGION_DIM, d_model), nn.LayerNorm(d_model))
        self.region_geometry = nn.Sequential(nn.Linear(4, d_model), nn.LayerNorm(d_model))
        self.ocr_projection = self.build_ocr_projection(d_model)
        self.ocr_geometry = nn.Sequential(nn.Linear(4, d_model), nn.LayerNorm(d_model))
        self.byte_embedding = nn.Embedding(257, min(64, d_model), padding_idx=0)
        self.byte_conv = nn.Conv1d(self.byte_embedding.embedding_dim, d_model, kernel_size=3, padding=1)
        self.ocr_norm = nn.LayerNorm(d_model)
        self.modality = nn.Parameter(torch.empty(3, d_model))
        self.token_source = nn.Embedding(2, d_model)
        self.words = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.vocab_bias = nn.Parameter(torch.zeros(vocab_size))
        self.pointer_query = nn.Linear(d_model, d_model)
        self.pointer_key = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, heads, feedforward_size, dropout,
                                       batch_first=True, norm_first=True),
            multimodal_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False,
        )
        for parameter in self.parameters():
            if parameter.ndim > 1:
                nn.init.xavier_uniform_(parameter)
        with torch.no_grad():
            self.words.weight[PAD].zero_()
            self.byte_embedding.weight[0].zero_()

    @staticmethod
    def build_ocr_projection(width):
        return nn.Sequential(nn.Linear(OCR_FEATURE_DIM, width), nn.LayerNorm(width))

    def embed_ocr(self, features, boxes, byte_ids):
        spelling = spelling_features(byte_ids, self.byte_embedding, self.byte_conv)
        return self.ocr_norm(self.ocr_projection(features) + self.ocr_geometry(boxes) + spelling)

    def visual_context(self, regions, mask, boxes, ocr_features, ocr_boxes, ocr_bytes):
        byte_mask = ocr_bytes != 0
        slots = ocr_bytes.shape[1]
        if not 1 <= slots <= self.max_ocr_tokens:
            raise ValueError("OCR slot count is outside the configured range")
        ocr = self.embed_ocr(ocr_features, ocr_boxes, ocr_bytes)
        visual = self.region_projection(regions) + self.region_geometry(boxes) + self.modality[0]
        context = torch.cat((visual, ocr + self.modality[1]), dim=1)
        prefix_padding = torch.cat((~mask, ~byte_mask.any(dim=-1)), dim=1)
        return context, prefix_padding, ocr

    def decode(self, tokens, context, prefix_padding, ocr):
        copied = tokens >= self.vocab_size
        copy_index = (tokens - self.vocab_size).clamp_min(0)
        copy_embeddings = ocr.gather(1, copy_index[..., None].expand(-1, -1, ocr.shape[-1]))
        word_embeddings = self.words(tokens.clamp_max(self.vocab_size - 1))
        text = torch.where(copied[..., None], copy_embeddings, word_embeddings)
        text_positions = torch.arange(text.shape[1], device=text.device)
        text = text + self.modality[2] + self.token_source(copied.long())
        text = text + sinusoidal_positions(text_positions, text.shape[-1]).to(text.dtype)
        hidden = self.dropout(torch.cat((context, text), dim=1))
        padding = torch.cat((prefix_padding, tokens == PAD), dim=1)
        visual_count = context.shape[1]
        # Visual tokens see the full visual prefix. Each text token sees only past text and itself.
        positions = torch.arange(hidden.shape[1], device=hidden.device)
        blocked = (positions[None, :] >= visual_count) & (positions[:, None] < positions[None, :])
        hidden = self.transformer(hidden, mask=blocked, src_key_padding_mask=padding, is_causal=False)
        caption = hidden[:, visual_count:]
        fixed = F.linear(caption, self.words.weight, self.vocab_bias)
        ocr_keys = self.pointer_key(hidden[:, visual_count - ocr.shape[1]:visual_count])
        copy = self.pointer_query(caption) @ ocr_keys.transpose(-1, -2) / math.sqrt(text.shape[-1])
        copy = copy.masked_fill(prefix_padding[:, None, -ocr.shape[1]:], -torch.inf)
        return torch.cat((fixed, copy), dim=-1)

    def loss(self, regions, mask, image_index, tokens, boxes, ocr_features, ocr_boxes, ocr_bytes,
             copy_targets):
        context = self.visual_context(regions, mask, boxes, ocr_features, ocr_boxes, ocr_bytes)
        scores = self.decode(tokens[:, :-1], *(value[image_index] for value in context))
        return copy_loss(scores, tokens[:, 1:], copy_targets[:, 1:], self.vocab_size)

    @torch.inference_mode()
    def generate(self, regions, mask, beam_size, max_words, min_words=DEFAULT_MIN_WORDS,
                 length_penalty=DEFAULT_LENGTH_PENALTY, *encoder_inputs):
        context = self.visual_context(regions, mask, *encoder_inputs)
        ocr_padding = context[1][:, -context[-1].shape[1]:]
        word_counts = (~ocr_padding).sum(dim=1) + self.vocab_size - len(SPECIAL_TOKENS)
        context = tuple(value.repeat_interleave(beam_size, dim=0) for value in context)

        def step(prefixes, state):
            return self.decode(prefixes, *context)[:, -1], state

        extended_size = self.vocab_size + context[-1].shape[1]
        return beam_search(regions, extended_size, step, (), beam_size, max_words, min_words,
                           length_penalty, word_counts=word_counts)
