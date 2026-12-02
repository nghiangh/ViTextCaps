"""Shared token preparation for the captioners that use SwinTextSpotter."""

import numpy as np
import torch

from .data import SPECIAL_TOKENS, normalize


OCR_BYTES = 48


def select_ocr_words(texts, scores, max_tokens):
    words, sources = [], []
    for index in np.argsort(-scores, kind="stable"):
        for word in normalize(texts[index]).split():
            if word in SPECIAL_TOKENS:
                continue
            sources.append(index)
            words.append(word)
            if len(words) == max_tokens:
                return words, sources
    return words, sources


def word_bytes(words):
    byte_ids = torch.zeros(max(1, len(words)), OCR_BYTES, dtype=torch.long)
    for index, word in enumerate(words):
        encoded = [byte + 1 for byte in word.encode("utf-8")[:OCR_BYTES]]
        byte_ids[index, :len(encoded)] = torch.tensor(encoded)
    return byte_ids
