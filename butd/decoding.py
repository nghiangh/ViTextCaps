"""Beam search shared by the image captioning baselines."""

import torch

from .data import BOS, EOS, PAD, SPECIAL_TOKENS, UNK


DEFAULT_MIN_WORDS = 1
DEFAULT_LENGTH_PENALTY = 0.7


def beam_search(regions, vocab_size, step, state, beam_size, max_words, min_words, length_penalty,
                *, word_counts=None, block_immediate_repeats=True):
    if not 0 <= min_words <= max_words:
        raise ValueError("min_words must be between zero and max_words")
    word_count = vocab_size - len(SPECIAL_TOKENS)
    if word_counts is None and min_words and word_count <= 0:
        raise ValueError("The vocabulary needs at least one caption word")

    batch_size = len(regions)
    if word_counts is None:
        word_counts = torch.full((batch_size,), word_count, device=regions.device)
    beam_word_counts = word_counts.repeat_interleave(beam_size)
    sequences = torch.full((batch_size, beam_size, 1), BOS, device=regions.device)
    scores = regions.new_full((batch_size, beam_size), -torch.inf)
    scores[:, 0] = 0
    lengths = torch.zeros_like(scores, dtype=torch.long)
    offsets = torch.arange(batch_size, device=regions.device)[:, None] * beam_size
    for index in range(max_words):
        prefixes = sequences.flatten(0, 1)
        previous = prefixes[:, -1]
        logits, state = step(prefixes, state)
        log_probs = logits.log_softmax(dim=-1)
        log_probs[:, [PAD, BOS, UNK]] = -torch.inf
        if block_immediate_repeats:
            previous_scores = log_probs.gather(1, previous[:, None])
            previous_scores = previous_scores.masked_fill(beam_word_counts[:, None] > 1, -torch.inf)
            log_probs.scatter_(1, previous[:, None], previous_scores)
        if index < min_words:
            can_continue = log_probs[:, len(SPECIAL_TOKENS):].isfinite().any(dim=1)
            log_probs[:, EOS].masked_fill_(can_continue, -torch.inf)
        finished = previous == EOS
        log_probs[finished] = -torch.inf
        log_probs[finished, EOS] = 0

        lengths = lengths + (~finished).view(batch_size, beam_size)
        candidates = scores[:, :, None] + log_probs.view(batch_size, beam_size, vocab_size)
        # Keep raw scores across steps and hold completed beam lengths fixed.
        penalty = ((5 + lengths) / 6).pow(length_penalty)
        ranks = (candidates / penalty[:, :, None]).flatten(1)
        chosen = ranks.topk(beam_size, dim=1).indices
        scores = candidates.flatten(1).gather(1, chosen)
        parents, next_tokens = chosen // vocab_size, chosen % vocab_size
        lengths = lengths.gather(1, parents)
        state = tuple(value[(offsets + parents).flatten()] for value in state)
        sequences = sequences.gather(1, parents[:, :, None].expand_as(sequences))
        sequences = torch.cat((sequences, next_tokens[:, :, None]), dim=2)
        if ((next_tokens == EOS) | scores.isneginf()).all():
            break
    return sequences[:, 0, 1:].tolist()
