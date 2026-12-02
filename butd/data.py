import json
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset


SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<unk>")
PAD, BOS, EOS, UNK = range(len(SPECIAL_TOKENS))
REGION_DIM = 2048
GRID_DIM = 1024
GRID_SIDE = 7
SEGMENTATION_DIM = 21


def normalize(caption):
    return " ".join(unicodedata.normalize("NFC", caption.lower()).split())


def load_splits(root):
    splits, stats = {}, {}
    held_out = set()
    for split in ("test", "dev", "train"):
        with (root / f"vitextcaps_{split}.json").open(encoding="utf-8") as file:
            annotations = json.load(file)
        captions = {}
        annotated_ids = set()
        for row in annotations.values():
            if "image_file" in row:
                image_id = Path(row["image_file"]).stem
            else:
                image_id = str(row["image_id"])
            annotated_ids.add(image_id)
            caption = normalize(row["caption"])
            if caption:
                captions.setdefault(image_id, {})[caption] = None
        splits[split] = {
            image_id: list(refs)
            for image_id, refs in captions.items()
            if image_id not in held_out
        }
        held_out.update(annotated_ids)
        stats[split] = {
            "annotation_rows": len(annotations),
            "original_images": len(annotated_ids),
            "images_without_nonempty_captions": len(annotated_ids) - len(captions),
            "images": len(splits[split]),
            "captions": sum(map(len, splits[split].values())),
        }
    return splits, stats


def build_vocab(references, min_count):
    counts = Counter(
        token for captions in references.values() for caption in captions
        for token in caption.split()
    )
    words = sorted(
        (token for token in counts if counts[token] >= min_count and token not in SPECIAL_TOKENS),
        key=lambda token: (-counts[token], token),
    )
    return list(SPECIAL_TOKENS) + words


def normalize_region_boxes(boxes, record, path):
    size = torch.tensor([record.get("width", 0), record.get("height", 0)], dtype=torch.float32)
    if not torch.isfinite(size).all() or (size <= 0).any():
        raise ValueError(f"Expected positive image width and height in {path}")
    return boxes / size.repeat(2)


class CaptionImages(Dataset):
    def __init__(self, references, features, vocab=None, max_words=40, *,
                 include_boxes=False, use_grids=False, include_grids=False,
                 segmentation_dir=None, segmentation_dim=SEGMENTATION_DIM):
        self.image_ids = list(references)
        self.features = features
        self.include_boxes = include_boxes
        self.use_grids = use_grids
        self.include_grids = include_grids
        self.segmentation_dir = segmentation_dir
        self.segmentation_dim = segmentation_dim
        self.captions = None
        if vocab is not None:
            token_to_id = {token: idx for idx, token in enumerate(vocab)}
            # Build caption tensors on access so worker startup needn't share one per caption.
            self.captions = [
                [
                    [BOS, *(
                        token_to_id.get(token, UNK) for token in caption.split()[:max_words]
                    ), EOS]
                    for caption in refs
                ]
                for refs in references.values()
            ]

    def __len__(self):
        return len(self.image_ids)

    def read_image(self, image_id):
        path = self.features / f"{image_id}.npy"
        # The supplied VinVL dictionaries contain pickled CPU tensors.
        return path, np.load(path, allow_pickle=True).item()

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        path, record = self.read_image(image_id)
        captions = None
        if self.captions is not None:
            captions = [torch.tensor(caption) for caption in self.captions[index]]
        features = self.read_features(record, path, self.use_grids,
                                      self.include_boxes or self.include_grids)
        if self.include_grids:
            regions, region_boxes = features
            grids, grid_boxes = self.read_features(record, path, True, True)
            if len(grids) != GRID_SIDE ** 2:
                raise ValueError(f"Expected a {GRID_SIDE}×{GRID_SIDE} feature grid in {path}")
            region_boxes = normalize_region_boxes(region_boxes, record, path)
            # VinVL stores grid coordinates in row/column order.
            grid_boxes = grid_boxes[:, [1, 0, 3, 2]]
            return image_id, regions, captions, region_boxes, grids, grid_boxes
        if self.segmentation_dir is not None:
            grids, = features
            if len(grids) != GRID_SIDE ** 2:
                raise ValueError(f"Expected a {GRID_SIDE}×{GRID_SIDE} feature grid in {path}")
            segmentation = self.read_segmentation(image_id)
            return image_id, grids, captions, segmentation
        return image_id, features[0], captions, *features[1:]

    def read_segmentation(self, image_id):
        path = self.segmentation_dir / f"{image_id}.npy"
        try:
            segmentation = torch.as_tensor(np.load(path, allow_pickle=False), dtype=torch.float32)
        except FileNotFoundError as error:
            raise FileNotFoundError(
                f"Missing segmentation features at {path}. Run ./run_difnet.sh extract first."
            ) from error
        expected = (GRID_SIDE ** 2, self.segmentation_dim)
        if segmentation.shape != expected or not torch.isfinite(segmentation).all():
            raise ValueError(f"Expected finite semantic features of shape {expected} in {path}")
        return segmentation

    @staticmethod
    def read_features(record, path, use_grids, include_boxes):
        feature_key, width = ("grid_features", GRID_DIM) if use_grids else ("region_features", REGION_DIM)
        if feature_key not in record:
            raise ValueError(f"Missing {feature_key} in {path}")
        regions = torch.as_tensor(record[feature_key], dtype=torch.float32)
        if regions.ndim != 2 or regions.shape[1] != width or regions.shape[0] == 0:
            raise ValueError(f"Expected nonempty {feature_key} with width {width} in {path}")
        if include_boxes:
            box_key = "grid_boxes" if use_grids else "region_boxes"
            if box_key not in record:
                raise ValueError(f"Missing {box_key} in {path}")
            boxes = torch.as_tensor(record[box_key], dtype=torch.float32)
            if use_grids and boxes.ndim == 3:
                boxes = boxes.squeeze(0)
            if boxes.shape != (len(regions), 4) or not torch.isfinite(boxes).all():
                raise ValueError(f"Expected one finite XYXY box per region in {path}")
            if (boxes[:, 2:] < boxes[:, :2]).any():
                raise ValueError(f"Found reversed XYXY box coordinates in {path}")
            return regions, boxes
        return (regions,)


def collate(examples):
    image_ids, rows, captions, *visual_rows = zip(*examples)
    regions = pad_sequence(rows, batch_first=True)
    visual = tuple(pad_sequence(values, batch_first=True) for values in visual_rows)
    counts = torch.tensor([len(row) for row in rows])
    mask = torch.arange(regions.shape[1]) < counts[:, None]
    if captions[0] is None:
        return image_ids, regions, mask, *visual
    caption_counts = torch.tensor([len(group) for group in captions])
    image_index = torch.arange(len(examples)).repeat_interleave(caption_counts)
    tokens = pad_sequence([caption for group in captions for caption in group],
                          batch_first=True, padding_value=PAD)
    return regions, mask, image_index, tokens, *visual


def loader(dataset, batch_size, workers, device, shuffle=False):
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
        collate_fn=getattr(dataset, "collate", collate), pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )
