"""Load scene text and its normalized layout for the UniTNT captioner."""

import numpy as np
import torch

from .data import PAD, UNK, CaptionImages
from .ocr_data import select_ocr_words, word_bytes


class UniTNTCaptionImages(CaptionImages):
    def __init__(self, references, features, vocab, max_words, *, training, ocr_dir, max_ocr_tokens):
        super().__init__(references, features, vocab if training else None, max_words)
        self.token_to_id = {word: index for index, word in enumerate(vocab)}
        self.ocr_dir = ocr_dir
        self.max_ocr_tokens = max_ocr_tokens

    def __getitem__(self, index):
        example = super().__getitem__(index)
        path = self.ocr_dir / f"{example[0]}.npy"
        record = np.load(path, allow_pickle=True).item()
        texts = record["texts"]
        scores = np.asarray(record["scores"], dtype=np.float32)
        boxes = np.asarray(record["boxes"], dtype=np.float32)
        if (scores.shape != (len(texts),) or boxes.shape != (len(texts), 4)
                or not np.isfinite(scores).all() or not np.isfinite(boxes).all()):
            raise ValueError(f"Invalid OCR scores or boxes in {path}")
        words, sources = select_ocr_words(texts, scores, self.max_ocr_tokens)
        # SwinTextSpotter proposals are ranked by confidence. Order selected words by row then x.
        order = sorted(range(len(words)), key=lambda i: (
            round(float(boxes[sources[i], [1, 3]].mean()) * 50),
            float(boxes[sources[i], 0]),
        ))
        words = [words[i] for i in order]
        ids = torch.tensor([self.token_to_id.get(word, UNK) for word in words] or [PAD])
        layout = torch.from_numpy(boxes[[sources[i] for i in order]]) if order else torch.zeros(1, 4)
        return *example, ids, layout, word_bytes(words)
