import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from butd.data import (
    BOS, EOS, PAD, REGION_DIM, SPECIAL_TOKENS, UNK, CaptionImages, collate, load_splits,
)


class CaptionBatchTest(unittest.TestCase):
    def test_file_names_match_legacy_image_ids_across_splits(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = {
                "test": {"0": {"image_file": "000028.jpg", "caption": "màu xanh"}},
                "dev": {},
                "train": {
                    "0": {"image_id": "000028", "caption": "màu trắng"},
                    "1": {"image_file": "000031.jpg", "caption": "màu đỏ"},
                },
            }
            for split, annotations in rows.items():
                (root / f"vitextcaps_{split}.json").write_text(
                    json.dumps(annotations), encoding="utf-8"
                )

            splits, _ = load_splits(root)

        self.assertEqual(splits["test"], {"000028": ["màu xanh"]})
        self.assertEqual(splits["train"], {"000031": ["màu đỏ"]})

    def test_collate_pads_captions_and_keeps_their_image_indices(self):
        with TemporaryDirectory() as tmp:
            features = Path(tmp)
            for image_id, region_count in (("1", 2), ("2", 1)):
                np.save(features / f"{image_id}.npy", {
                    "region_features": np.zeros((region_count, REGION_DIM), dtype=np.float32),
                })
            dataset = CaptionImages(
                {"1": ["màu xanh", "chữ"], "2": ["xanh xanh xanh"]},
                features,
                [*SPECIAL_TOKENS, "xanh", "màu"],
                max_words=2,
            )
            _, mask, image_index, tokens = collate([dataset[0], dataset[1]])

        self.assertEqual(mask.tolist(), [[True, True], [True, False]])
        self.assertEqual(image_index.tolist(), [0, 0, 1])
        self.assertEqual(tokens.tolist(), [
            [BOS, UNK + 2, UNK + 1, EOS],
            [BOS, UNK, EOS, PAD],
            [BOS, UNK + 1, UNK + 1, EOS],
        ])


if __name__ == "__main__":
    unittest.main()
