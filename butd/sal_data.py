"""Batch VinVL objects and SwinTextSpotter spans for SaL-Captioner."""

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from .data import CaptionImages, normalize, normalize_region_boxes
from .m4c_data import OCR_VISUAL_DIM


class SaLImages(CaptionImages):
    def __init__(self, references, features, ocr_dir, max_objects, max_ocr_regions, *, training):
        super().__init__(references, features)
        self.references = references
        self.ocr_dir = ocr_dir
        self.max_objects = max_objects
        self.max_ocr_regions = max_ocr_regions
        self.training = training

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        path, record = self.read_image(image_id)
        regions, boxes = self.read_features(record, path, False, True)
        boxes = normalize_region_boxes(boxes, record, path)[:self.max_objects]
        regions = regions[:self.max_objects]
        names = record.get("object_list", [])
        names = [normalize(label) if isinstance(label, str) else "" for label in names[:len(regions)]]
        names += [""] * (len(regions) - len(names))

        ocr_path = self.ocr_dir / f"{image_id}.npy"
        ocr = np.load(ocr_path, allow_pickle=True).item()
        texts = [normalize(text) for text in ocr["texts"]]
        count = len(texts)
        arrays = {}
        for key, shape in (("det_features", (count, OCR_VISUAL_DIM)),
                           ("rec_features", (count, OCR_VISUAL_DIM)),
                           ("scores", (count,)), ("boxes", (count, 4))):
            value = np.asarray(ocr[key], dtype=np.float32)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Expected finite {key} with shape {shape} in {ocr_path}")
            arrays[key] = value
        selected = [index for index in np.argsort(-arrays["scores"], kind="stable") if texts[index]]
        layout = arrays["boxes"]
        selected = sorted(selected[:self.max_ocr_regions], key=lambda index: (
            round(float(layout[index, [1, 3]].mean()) * 50), float(layout[index, 0]),
        ))
        if selected:
            ocr_features = torch.from_numpy(np.concatenate((
                arrays["det_features"][selected], arrays["rec_features"][selected],
            ), axis=-1))
            ocr_boxes = torch.from_numpy(layout[selected])
        else:
            ocr_features = torch.zeros(1, 2 * OCR_VISUAL_DIM)
            ocr_boxes = torch.zeros(1, 4)
        captions = self.references[image_id] if self.training else ()
        return image_id, regions, boxes, names, [texts[i] for i in selected], ocr_features, ocr_boxes, captions


class SaLBatch:
    def __init__(self, tokenizer, max_ocr_tokens, max_caption_tokens):
        self.tokenizer = tokenizer
        self.max_ocr_tokens = max_ocr_tokens
        self.max_caption_tokens = max_caption_tokens
        self.prompt = torch.tensor(tokenizer("mô tả ảnh:", add_special_tokens=False).input_ids)

    def ocr_sequence(self, spans):
        ids, sources, separators = [], [], []
        for index, span in enumerate(spans):
            remaining = self.max_ocr_tokens - len(ids)
            if remaining < 2:
                break
            span = span[:remaining - 1]
            if not span:
                continue
            ids.extend([*span, self.tokenizer.pad_token_id])
            sources.extend([index] * (len(span) + 1))
            separators.extend([False] * len(span) + [True])
        return (torch.tensor(ids or [self.tokenizer.pad_token_id], dtype=torch.long),
                torch.tensor(sources or [-1], dtype=torch.long),
                torch.tensor(separators or [False]))

    def __call__(self, examples):
        image_ids, regions, boxes, names, texts, ocr_features, ocr_boxes, captions = zip(*examples)
        n_regions = [len(row) for row in regions]
        object_text = self.tokenizer(
            [name for row in names for name in row], padding="max_length", truncation=True, max_length=8,
            add_special_tokens=False, return_tensors="pt",
        )
        flat_spans = [text for row in texts for text in row]
        all_ids = iter(self.tokenizer(flat_spans, add_special_tokens=False, truncation=True,
                                      max_length=self.max_ocr_tokens).input_ids if flat_spans else [])
        ocr_sequences = [self.ocr_sequence([next(all_ids) for _ in row]) for row in texts]
        ocr_ids, ocr_sources, separators = zip(*ocr_sequences)
        pad_id = self.tokenizer.pad_token_id
        regions = pad_sequence(regions, batch_first=True)
        visual = {
            "regions": regions,
            "region_mask": torch.arange(regions.shape[1]) < torch.tensor(n_regions)[:, None],
            "region_boxes": pad_sequence(boxes, batch_first=True),
            "object_ids": pad_sequence(object_text.input_ids.split(n_regions), batch_first=True,
                                       padding_value=pad_id),
            "object_word_mask": pad_sequence(object_text.attention_mask.split(n_regions), batch_first=True),
            "ocr_features": pad_sequence(ocr_features, batch_first=True),
            "ocr_boxes": pad_sequence(ocr_boxes, batch_first=True),
            "ocr_ids": pad_sequence(ocr_ids, batch_first=True, padding_value=pad_id),
            "ocr_sources": pad_sequence(ocr_sources, batch_first=True, padding_value=-1),
            "separators": pad_sequence(separators, batch_first=True),
            "prompt_ids": self.prompt.repeat(len(image_ids), 1),
        }
        if not captions[0]:
            return image_ids, visual
        image_index = torch.arange(len(image_ids)).repeat_interleave(torch.tensor(list(map(len, captions))))
        targets = self.tokenizer([caption for row in captions for caption in row], padding=True,
                                 truncation=True, max_length=self.max_caption_tokens, return_tensors="pt")
        labels = targets.input_ids.masked_fill(targets.attention_mask == 0, -100)
        return image_ids, visual, image_index, labels
