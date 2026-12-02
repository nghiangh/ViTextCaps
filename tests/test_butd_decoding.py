import unittest

import torch
from torch import nn

from butd.data import BOS, EOS, PAD, UNK
from butd.model import BUTD


WORD, OTHER_WORD = UNK + 1, UNK + 2


class ScriptedDecoder(BUTD):
    """Use one-hot token embeddings and fixed next-token probabilities."""

    def __init__(self, transitions):
        nn.Module.__init__(self)
        vocab_size = len(transitions)
        self.embedding = nn.Embedding.from_pretrained(torch.eye(vocab_size))
        self.output = nn.Linear(vocab_size, vocab_size, bias=False)
        with torch.no_grad():
            self.output.weight.copy_(torch.tensor(transitions).clamp_min(1e-12).log().T)

    def encode(self, regions, mask):
        return (regions,)

    def initial_state(self, regions, count):
        return (regions.new_zeros(count, self.embedding.embedding_dim),) * 4

    def step(self, word_embedding, state, visual):
        return state[0], state[1], word_embedding, state[3]


class BeamSearchTest(unittest.TestCase):
    def setUp(self):
        self.regions = torch.zeros(2, 1, 1)
        self.mask = torch.ones(2, 1, dtype=torch.bool)
        self.transitions = [[0.] * (OTHER_WORD + 1) for _ in range(OTHER_WORD + 1)]

    def captions(self, model, **kwargs):
        sequences = model.generate(self.regions, self.mask, beam_size=3, max_words=8, **kwargs)
        return [sequence[:sequence.index(EOS)] if EOS in sequence else sequence
                for sequence in sequences]

    def test_eos_is_blocked_until_the_minimum_length(self):
        for token in (BOS, WORD, OTHER_WORD):
            self.transitions[token][EOS] = .6
            self.transitions[token][PAD] = .25
            self.transitions[token][WORD] = .1
            self.transitions[token][OTHER_WORD] = .05
        model = ScriptedDecoder(self.transitions)

        self.assertEqual(self.captions(model, min_words=0, length_penalty=0), [[], []])
        self.assertEqual(self.captions(model, min_words=2),
                         [[WORD, OTHER_WORD], [WORD, OTHER_WORD]])

    def test_beam_can_fill_minimum_length_in_a_one_word_vocabulary(self):
        transitions = [[0.] * (WORD + 1) for _ in range(WORD + 1)]
        for token in (BOS, WORD):
            transitions[token][EOS] = .9
            transitions[token][WORD] = .1

        self.assertEqual(self.captions(ScriptedDecoder(transitions), min_words=3),
                         [[WORD, WORD, WORD], [WORD, WORD, WORD]])

    def test_length_penalty_can_prefer_a_longer_caption(self):
        self.transitions[BOS][WORD] = 1.
        self.transitions[WORD][EOS] = .51
        self.transitions[WORD][OTHER_WORD] = .49
        self.transitions[OTHER_WORD][EOS] = 1.
        model = ScriptedDecoder(self.transitions)

        self.assertEqual(self.captions(model, length_penalty=0), [[WORD], [WORD]])
        self.assertEqual(self.captions(model, length_penalty=0.7),
                         [[WORD, OTHER_WORD], [WORD, OTHER_WORD]])


if __name__ == "__main__":
    unittest.main()
