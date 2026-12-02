import torch
from torch import nn

from .data import PAD, REGION_DIM
from .decoding import DEFAULT_LENGTH_PENALTY, DEFAULT_MIN_WORDS
from .recurrent import RecurrentCaptioner


class BUTD(RecurrentCaptioner):
    """Up-Down captioning decoder from Anderson et al., Section 3.2."""

    def __init__(self, vocab_size, hidden_size, embed_size, attention_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=PAD)
        self.attention_lstm = nn.LSTMCell(hidden_size + REGION_DIM + embed_size, hidden_size)
        self.region_key = nn.Linear(REGION_DIM, attention_size)
        self.query = nn.Linear(hidden_size, attention_size, bias=False)
        self.attention_score = nn.Linear(attention_size, 1, bias=False)
        self.language_lstm = nn.LSTMCell(REGION_DIM + hidden_size, hidden_size)
        self.output = nn.Linear(hidden_size, vocab_size)

    def encode(self, regions, mask):
        mean = regions.sum(dim=1) / mask.sum(dim=1, keepdim=True)
        return regions, mask, mean, self.region_key(regions)

    def initial_state(self, regions, count):
        zero = regions.new_zeros(count, self.language_lstm.hidden_size)
        return zero, zero, zero, zero

    def step(self, word_embedding, state, visual):
        regions, mask, mean, keys = visual
        attention_h, attention_c, language_h, language_c = state
        attention_h, attention_c = self.attention_lstm(
            torch.cat((language_h, mean, word_embedding), dim=-1), (attention_h, attention_c)
        )
        logits = self.attention_score(
            torch.tanh(keys + self.query(attention_h)[:, None])
        ).squeeze(-1)
        weights = logits.masked_fill(~mask, -torch.inf).softmax(dim=-1)
        context = torch.bmm(weights[:, None], regions).squeeze(1)
        language_h, language_c = self.language_lstm(
            torch.cat((context, attention_h), dim=-1), (language_h, language_c)
        )
        return attention_h, attention_c, language_h, language_c

