"""Multimodal Attention Captioner with OCR Spatial Relationships."""

import torch
from torch import nn
from torch.nn import functional as F

from .data import PAD, REGION_DIM, SPECIAL_TOKENS
from .decoding import DEFAULT_LENGTH_PENALTY, DEFAULT_MIN_WORDS, beam_search
from .m4c_data import OCR_FEATURE_DIM
from .ocr import copy_loss, spelling_features


def relative_directions(boxes):
    centers = (boxes[..., :2] + boxes[..., 2:]) * 0.5
    return F.normalize(centers[:, None, :] - centers[:, :, None], dim=-1, eps=1e-6)


class AdditiveAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.key = nn.Linear(width, width)
        self.query = nn.Linear(width, width, bias=False)
        self.score = nn.Linear(width, 1, bias=False)

    def scores(self, keys, query):
        return self.score((keys + self.query(query)[:, None]).tanh()).squeeze(-1)

    def forward(self, values, keys, query, mask):
        # Finite sentinel and zeroed weights allow attention over an empty OCR set.
        scores = self.scores(keys, query).masked_fill(~mask, torch.finfo(keys.dtype).min)
        weights = scores.softmax(dim=-1).masked_fill(~mask, 0)
        return torch.bmm(weights[:, None], values).squeeze(1)


class MMASRCaptioner(nn.Module):
    def __init__(self, vocab_size, d_model, dropout, max_ocr_tokens=50):
        super().__init__()
        self.vocab_size = vocab_size
        self.width = d_model
        self.max_ocr_tokens = max_ocr_tokens
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.byte_embedding = nn.Embedding(257, min(d_model, 64), padding_idx=0)
        self.byte_conv = nn.Conv1d(self.byte_embedding.embedding_dim, d_model, 3, padding=1)
        self.object_features = nn.Linear(REGION_DIM, d_model)
        self.object_boxes = nn.Linear(4, d_model)
        self.object_norm = nn.LayerNorm(d_model)
        self.ocr_features = nn.Linear(OCR_FEATURE_DIM, d_model)
        self.ocr_boxes = nn.Linear(4, d_model)
        self.ocr_norm = nn.LayerNorm(d_model)
        self.attention_lstm = nn.LSTMCell(4 * d_model, d_model)
        self.visual_lstm = nn.LSTMCell(2 * d_model, d_model)
        self.language_lstm = nn.LSTMCell(3 * d_model, d_model)
        self.object_attention = AdditiveAttention(d_model)
        self.ocr_attention = AdditiveAttention(d_model)
        self.pointer = AdditiveAttention(d_model)
        self.angle = nn.Sequential(nn.Linear(2, d_model), nn.Tanh(), nn.Linear(d_model, 1))
        self.output = nn.Linear(d_model, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def encode(self, regions, mask, boxes, ocr_features, ocr_boxes, byte_ids):
        if not 1 <= byte_ids.shape[1] <= self.max_ocr_tokens:
            raise ValueError("OCR slot count is outside the configured range")
        objects = self.object_norm(self.object_features(regions) + self.object_boxes(boxes))
        spelling = spelling_features(byte_ids, self.byte_embedding, self.byte_conv)
        ocr = self.ocr_norm(self.ocr_features(ocr_features) + self.ocr_boxes(ocr_boxes) + spelling)
        ocr_mask = (byte_ids != 0).any(dim=-1)
        object_mean = objects.masked_fill(~mask[..., None], 0).sum(dim=1) / mask.sum(dim=1, keepdim=True)
        ocr_mean = ocr.masked_fill(~ocr_mask[..., None], 0).sum(dim=1) / ocr_mask.sum(dim=1, keepdim=True).clamp_min(1)
        angles = self.angle(relative_directions(ocr_boxes)).squeeze(-1)
        return (objects, mask, object_mean, self.object_attention.key(objects),
                ocr, ocr_mask, ocr_mean, self.ocr_attention.key(ocr), self.pointer.key(ocr), angles)

    def initial_state(self, regions, count):
        return (regions.new_zeros(count, self.width),) * 6

    def step(self, previous, state, visual):
        (objects, object_mask, object_mean, object_keys,
         ocr, ocr_mask, ocr_mean, ocr_keys, pointer_keys, angles) = visual
        copied = previous >= self.vocab_size
        slot = (previous - self.vocab_size).clamp_min(0)
        batch = torch.arange(len(previous), device=previous.device)
        embedding = torch.where(copied[:, None], ocr[batch, slot],
                                self.embedding(previous.clamp_max(self.vocab_size - 1)))
        attention_h, attention_c = self.attention_lstm(
            torch.cat((embedding, object_mean, ocr_mean, state[4]), dim=-1), state[:2],
        )
        objects_attended = self.object_attention(objects, object_keys, attention_h, object_mask)
        visual_h, visual_c = self.visual_lstm(
            torch.cat((attention_h, objects_attended), dim=-1), state[2:4],
        )
        ocr_attended = self.ocr_attention(ocr, ocr_keys, visual_h, ocr_mask)
        language_h, language_c = self.language_lstm(
            torch.cat((attention_h, visual_h, ocr_attended), dim=-1), state[4:],
        )
        hidden = self.dropout(language_h)
        copy_scores = self.pointer.scores(pointer_keys, hidden)
        # Use the previous copy's angle row only when there is a valid source OCR slot.
        has_source = copied & ocr_mask[batch, slot]
        copy_scores = copy_scores + angles[batch, slot].masked_fill(~has_source[:, None], 0)
        copy_scores = copy_scores.masked_fill(~ocr_mask, -torch.inf)
        scores = torch.cat((self.output(hidden), copy_scores), dim=-1)
        return scores, (attention_h, attention_c, visual_h, visual_c, language_h, language_c)

    def loss(self, regions, mask, image_index, tokens, boxes, ocr_features, ocr_boxes, byte_ids,
             copy_targets):
        visual = tuple(value[image_index] for value in
                       self.encode(regions, mask, boxes, ocr_features, ocr_boxes, byte_ids))
        state = self.initial_state(regions, len(tokens))
        matches = copy_targets[:, :-1]
        # Teacher forcing uses a copy history whenever a matching OCR slot exists.
        previous = torch.where(matches.any(dim=-1), self.vocab_size + matches.long().argmax(dim=-1),
                               tokens[:, :-1])
        logits = []
        for token in previous.unbind(dim=1):
            scores, state = self.step(token, state, visual)
            logits.append(scores)
        return copy_loss(torch.stack(logits, dim=1), tokens[:, 1:], copy_targets[:, 1:], self.vocab_size)

    @torch.inference_mode()
    def generate(self, regions, mask, beam_size, max_words, min_words=DEFAULT_MIN_WORDS,
                 length_penalty=DEFAULT_LENGTH_PENALTY, *encoder_inputs):
        visual = self.encode(regions, mask, *encoder_inputs)
        ocr_mask = visual[5]
        word_counts = ocr_mask.sum(dim=1) + self.vocab_size - len(SPECIAL_TOKENS)
        visual = tuple(value.repeat_interleave(beam_size, dim=0) for value in visual)
        state = self.initial_state(regions, len(regions) * beam_size)

        def step(prefixes, previous_state):
            return self.step(prefixes[:, -1], previous_state, visual)

        return beam_search(regions, self.vocab_size + ocr_mask.shape[1], step, state, beam_size,
                           max_words, min_words, length_penalty, word_counts=word_counts)
