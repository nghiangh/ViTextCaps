"""Shared teacher forcing and beam search for recurrent captioners."""

import torch
from torch import nn
from torch.nn import functional as F

from .data import PAD
from .decoding import DEFAULT_LENGTH_PENALTY, DEFAULT_MIN_WORDS, beam_search


class RecurrentCaptioner(nn.Module):
    def prediction_state(self, state):
        return state[2]

    def loss(self, regions, mask, image_index, tokens):
        visual = tuple(value[image_index] for value in self.encode(regions, mask))
        state = self.initial_state(regions, len(tokens))
        embeddings = self.embedding(tokens[:, :-1])
        hidden = []
        for embedding in embeddings.unbind(dim=1):
            state = self.step(embedding, state, visual)
            hidden.append(self.prediction_state(state))
        targets = tokens[:, 1:]
        valid = targets != PAD
        logits = self.output(torch.stack(hidden, dim=1)[valid])
        return F.cross_entropy(logits, targets[valid])

    @torch.inference_mode()
    def generate(self, regions, mask, beam_size, max_words, min_words=DEFAULT_MIN_WORDS,
                 length_penalty=DEFAULT_LENGTH_PENALTY):
        visual = tuple(value.repeat_interleave(beam_size, dim=0)
                       for value in self.encode(regions, mask))
        state = self.initial_state(regions, len(regions) * beam_size)

        def step(prefixes, previous_state):
            next_state = self.step(self.embedding(prefixes[:, -1]), previous_state, visual)
            return self.output(self.prediction_state(next_state)), next_state

        return beam_search(regions, self.output.out_features, step, state,
                           beam_size, max_words, min_words, length_penalty)
