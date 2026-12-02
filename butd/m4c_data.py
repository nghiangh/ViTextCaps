"""Align ViTextCaps captions with per-image SwinTextSpotter copy candidates."""

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .data import BOS, EOS, PAD, UNK, CaptionImages, collate, normalize_region_boxes
from .ocr_data import select_ocr_words, word_bytes


OCR_VISUAL_DIM = 256
OCR_FEATURE_DIM = 2 * OCR_VISUAL_DIM + 1


def read_ocr(path, max_tokens):
    record = np.load(path, allow_pickle=True).item()
    texts = record["texts"]
    count = len(texts)
    arrays = {}
    for key, shape in (
        ("det_features", (count, OCR_VISUAL_DIM)), ("rec_features", (count, OCR_VISUAL_DIM)),
        ("scores", (count,)), ("boxes", (count, 4)),
    ):
        array = np.asarray(record[key], dtype=np.float32)
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"Expected finite {key} with shape {shape} in {path}")
        arrays[key] = array
    scores = arrays["scores"]
    words, sources = select_ocr_words(texts, scores, max_tokens)

    # Give empty images a masked slot so decoder gathers also work for OCR-free batches.
    slots = max(1, len(words))
    features = torch.zeros(slots, OCR_FEATURE_DIM)
    boxes = torch.zeros(slots, 4)
    if words:
        features[:] = torch.from_numpy(np.concatenate((
            arrays["det_features"][sources], arrays["rec_features"][sources], scores[sources, None],
        ), axis=1))
        boxes[:] = torch.from_numpy(arrays["boxes"][sources])
    return words, features, boxes, word_bytes(words)


class M4CCaptionImages(CaptionImages):
    def __init__(self, references, features, vocab=None, max_words=40, *, ocr_dir, max_ocr_tokens):
        super().__init__(references, features)
        self.ocr_dir = ocr_dir
        self.max_ocr_tokens = max_ocr_tokens
        self.vocab = {word: idx for idx, word in enumerate(vocab)} if vocab is not None else None
        self.words = (
            [[caption.split()[:max_words] for caption in refs] for refs in references.values()]
            if vocab is not None else None
        )

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        path, record = self.read_image(image_id)
        regions, boxes = self.read_features(record, path, False, True)
        boxes = normalize_region_boxes(boxes, record, path)
        words, ocr_features, ocr_boxes, byte_ids = read_ocr(
            self.ocr_dir / f"{image_id}.npy", self.max_ocr_tokens,
        )
        captions = None if self.words is None else [
            self.encode_caption(caption, words, len(byte_ids)) for caption in self.words[index]
        ]
        return image_id, regions, captions, boxes, ocr_features, ocr_boxes, byte_ids, words

    def encode_caption(self, caption, words, slots):
        copy_indices = {}
        for index, word in enumerate(words):
            copy_indices.setdefault(word, []).append(index)
        # Each target can match several OCR slots and a fixed vocabulary word.
        targets = torch.zeros(len(caption) + 2, slots, dtype=torch.bool)
        tokens = [BOS]
        for position, word in enumerate(caption, start=1):
            matches = copy_indices.get(word, [])
            targets[position, matches] = True
            fallback = len(self.vocab) + matches[0] if matches else UNK
            tokens.append(self.vocab.get(word, fallback))
        return torch.tensor([*tokens, EOS]), targets

    @staticmethod
    def collate(examples):
        if examples[0][2] is None:
            return (*collate([row[:-1] for row in examples]), tuple(row[-1] for row in examples))
        batch = collate([
            (image_id, regions, [tokens for tokens, _ in captions], *features)
            for image_id, regions, captions, *features, _ in examples
        ])
        slots = batch[-1].shape[1]
        copy_targets = pad_sequence([
            F.pad(targets, (0, slots - targets.shape[1]))
            for row in examples for _, targets in row[2]
        ], batch_first=True)
        return *batch, copy_targets


class CNMTCaptionImages(M4CCaptionImages):
    def __init__(self, references, features, vocab, max_words, *, training, ocr_dir, max_ocr_tokens):
        super().__init__(references, features, vocab if training else None, max_words,
                         ocr_dir=ocr_dir, max_ocr_tokens=max_ocr_tokens)
        self.fixed_ids = {word: index for index, word in enumerate(vocab)}

    def __getitem__(self, index):
        *sample, words = super().__getitem__(index)
        # Duplicate OCR-only words share the first OCR slot as their canonical ID.
        first_copy = {}
        aliases = []
        for position, word in enumerate(words):
            canonical = first_copy.setdefault(word, len(self.fixed_ids) + position)
            aliases.append(self.fixed_ids.get(word, canonical))
        return *sample, torch.tensor(aliases or [PAD], dtype=torch.long), words
