"""Confidence-aware Non-repetitive Multimodal Transformer."""

import torch
from torch import nn
from torch.nn import functional as F

from .data import PAD, SPECIAL_TOKENS, UNK
from .decoding import DEFAULT_LENGTH_PENALTY, DEFAULT_MIN_WORDS, beam_search
from .m4c import M4CCaptioner
from .m4c_data import OCR_FEATURE_DIM
from .ocr import spelling_features


def merge_copy_scores(scores, aliases, vocab_size):
    fixed, copies = scores.split((vocab_size, aliases.shape[-1]), dim=-1)
    shared = (aliases >= len(SPECIAL_TOKENS)) & (aliases < vocab_size)
    slots = aliases.masked_fill(~shared, PAD)[:, None].expand_as(copies)
    fixed = fixed.scatter_add(-1, slots, copies.masked_fill(~shared[:, None], 0))
    return torch.cat((fixed, copies), dim=-1)


def suppress_repetition(scores, prefixes, aliases, vocab_size, common_words):
    sources = aliases.gather(1, (prefixes - vocab_size).clamp_min(0))
    words = torch.where(prefixes < vocab_size, prefixes, sources)
    mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, words, True)
    mask[:, :min(vocab_size, len(SPECIAL_TOKENS) + common_words)] = False
    blocked = torch.cat((mask[:, :vocab_size], mask.gather(1, aliases)), dim=-1)
    return scores.masked_fill(blocked, -torch.inf)


def caption_bce(scores, targets, copy_targets, vocab_size):
    valid_tokens = (targets != PAD) & (targets != UNK)
    scores = scores[valid_tokens]
    targets = targets[valid_tokens]
    fixed = torch.arange(vocab_size, device=scores.device) == targets[:, None]
    positives = torch.cat((fixed, copy_targets[valid_tokens]), dim=-1)
    valid_slots = ~scores.isneginf()
    losses = F.binary_cross_entropy_with_logits(scores.masked_fill(~valid_slots, 0),
                                               positives.to(scores.dtype), reduction="none")
    return losses.masked_fill(~valid_slots, 0).sum() / valid_tokens.sum().clamp_min(1)


class CNMTCaptioner(M4CCaptioner):
    def __init__(self, vocab_size, d_model, heads, multimodal_layers, feedforward_size,
                 dropout, max_ocr_tokens=50, common_words=20):
        super().__init__(vocab_size, d_model, heads, multimodal_layers, feedforward_size,
                         dropout, max_ocr_tokens)
        self.common_words = common_words
        self.confidence = nn.Sequential(nn.Linear(1, d_model), nn.LayerNorm(d_model))

    @staticmethod
    def build_ocr_projection(width):
        return nn.Linear(OCR_FEATURE_DIM - 1, width)

    def embed_ocr(self, features, boxes, byte_ids):
        appearance, confidence = features.split((OCR_FEATURE_DIM - 1, 1), dim=-1)
        spelling = spelling_features(byte_ids, self.byte_embedding, self.byte_conv)
        return (self.ocr_norm(self.ocr_projection(appearance) + spelling)
                + self.ocr_geometry(boxes) + self.confidence(confidence))

    def loss(self, regions, mask, image_index, tokens, boxes, ocr_features, ocr_boxes, ocr_bytes,
             aliases, copy_targets):
        context = self.visual_context(regions, mask, boxes, ocr_features, ocr_boxes, ocr_bytes)
        raw = self.decode(tokens[:, :-1], *(value[image_index] for value in context))
        scores = merge_copy_scores(raw, aliases[image_index], self.vocab_size)
        return caption_bce(scores, tokens[:, 1:], copy_targets[:, 1:], self.vocab_size)

    @torch.inference_mode()
    def generate(self, regions, mask, beam_size, max_words, min_words=DEFAULT_MIN_WORDS,
                 length_penalty=DEFAULT_LENGTH_PENALTY, *encoder_inputs):
        boxes, ocr_features, ocr_boxes, ocr_bytes, aliases = encoder_inputs
        visual = self.visual_context(regions, mask, boxes, ocr_features, ocr_boxes, ocr_bytes)
        word_counts = (~visual[1][:, -aliases.shape[1]:]).sum(dim=1)
        word_counts = word_counts + self.vocab_size - len(SPECIAL_TOKENS)
        visual = tuple(value.repeat_interleave(beam_size, dim=0) for value in visual)
        aliases = aliases.repeat_interleave(beam_size, dim=0)

        def step(prefixes, state):
            raw_scores = self.decode(prefixes, *visual)[:, -1:]
            scores = merge_copy_scores(raw_scores, aliases, self.vocab_size).squeeze(1)
            return suppress_repetition(scores, prefixes, aliases, self.vocab_size, self.common_words), state

        return beam_search(regions, self.vocab_size + aliases.shape[1], step, (), beam_size,
                           max_words, min_words, length_penalty, word_counts=word_counts,
                           block_immediate_repeats=False)
