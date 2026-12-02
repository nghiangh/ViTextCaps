import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from butd.data import GRID_DIM, GRID_SIDE, SPECIAL_TOKENS, CaptionImages, collate
from butd.difnet import DIFNetCaptioner
from extract_difnet_segmentation import pool_semantic_map, save_features


class DIFNetTest(unittest.TestCase):
    def test_segmentation_pooling_follows_grid_order(self):
        labels = torch.zeros(2 * GRID_SIDE, 2 * GRID_SIDE, dtype=torch.long)
        labels[2:4, 4:6] = 1
        features = pool_semantic_map(labels, num_classes=2)
        self.assertEqual(features.shape, (GRID_SIDE ** 2, 2))
        self.assertEqual(features[:, 1].nonzero().flatten().tolist(), [GRID_SIDE + 2])
        torch.testing.assert_close(features.sum(dim=1), torch.ones(GRID_SIDE ** 2))

    def test_train_and_decode_with_both_visual_streams(self):
        torch.manual_seed(42)
        count = GRID_SIDE ** 2
        grids = torch.randn(count, GRID_DIM)
        semantic = pool_semantic_map(torch.randint(3, (14, 14)), num_classes=3)
        model = DIFNetCaptioner(6, 16, 4, 2, 1, 32, 0, segmentation_dim=3)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            segmentations = root / "segmentation"
            segmentations.mkdir()
            np.save(root / "42.npy", {"grid_features": grids.numpy()})
            save_features(segmentations / "42.npy", semantic.numpy())
            dataset = CaptionImages({"42": ["màu xanh"]}, root, [*SPECIAL_TOKENS, "màu", "xanh"],
                                    use_grids=True, segmentation_dir=segmentations, segmentation_dim=3)
            batch = collate([dataset[0]])
        torch.testing.assert_close(batch[-1][0], semantic)
        loss = model.loss(*batch)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        fusion = model.encoder.fusion[0]
        for module in (model.region_projection[0], model.encoder.segmentation_projection[0],
                       fusion.shared_norm, *fusion.attention_norms, *fusion.feedforward_norms):
            self.assertGreater(module.weight.grad.norm().item(), 0)
        model.eval()
        grids, mask, _, tokens, semantic = batch
        with torch.inference_mode():
            memory = model.encode(grids, ~mask, semantic)
            changed = model.encode(grids, ~mask, semantic.roll(1, dims=1))
            self.assertFalse(torch.allclose(memory, changed))
            sequence = model.generate(grids, mask, 2, 3, 1, 0.7, semantic)
            self.assertEqual(len(sequence), len(tokens))


if __name__ == "__main__":
    unittest.main()
