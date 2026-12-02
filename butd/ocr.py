"""Shared OCR spelling features and supervision for dynamic vocabularies."""

import torch

from .data import PAD


def spelling_features(byte_ids, embedding, convolution):
    batch, slots, length = byte_ids.shape
    embedded = embedding(byte_ids).reshape(batch * slots, length, -1)
    spelling = convolution(embedded.transpose(1, 2)).relu().reshape(batch, slots, -1, length)
    return spelling.masked_fill(byte_ids[:, :, None] == 0, 0).amax(dim=-1)


def copy_loss(scores, targets, copy_targets, vocab_size):
    """Sum the probabilities of the fixed word and all matching OCR slots."""
    valid = targets != PAD
    targets, scores = targets[valid], scores[valid]
    fixed = scores.gather(1, targets[:, None]).masked_fill(targets[:, None] >= vocab_size, -torch.inf)
    copies = scores[:, vocab_size:].masked_fill(~copy_targets[valid], -torch.inf)
    return (scores.logsumexp(dim=-1) - torch.cat((fixed, copies), dim=-1).logsumexp(dim=-1)).mean()
