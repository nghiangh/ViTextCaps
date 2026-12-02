import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from butd.data import GRID_DIM, GRID_SIDE, REGION_DIM, SPECIAL_TOKENS, CaptionImages, collate
from butd.dlct import ComprehensiveRelationAttention, DLCTCaptioner, alignment_graph


class DLCTTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_grid_attention_accepts_bias_sliced_from_aligned_cuda_rows(self):
        grids = GRID_SIDE ** 2
        regions = 63
        total = regions + grids
        attention = ComprehensiveRelationAttention(256, 8, 0.1).cuda()
        hidden = torch.randn(2, grids, 256, device="cuda")
        bias = torch.randn(2, 8, total, total, device="cuda", requires_grad=True)
        output = attention(hidden, torch.zeros_like(hidden), bias[:, :, regions:, regions:])
        self.assertTrue(torch.isfinite(output).all())
        output[..., 0].mean().backward()
        self.assertTrue(torch.isfinite(bias.grad).all())
        self.assertGreater(bias.grad.norm().item(), 0)

    def test_alignment_connects_only_intersecting_regions_and_grids(self):
        regions = torch.tensor([[[0., 0., .5, 1.], [.5, 0., 1., 1.], [0., 0., 1., 1.]]])
        grids = torch.tensor([[[0., 0., .5, .5], [.5, 0., 1., .5], [.5, .5, 1., 1.]]])
        graph = alignment_graph(regions, grids, torch.tensor([[False, True, True]]))
        expected = torch.diag(torch.tensor([True, False, False, True, True, True]))
        expected[0, 3] = expected[3, 0] = True
        torch.testing.assert_close(graph[0], expected)

    def test_dual_features_train_and_decode_with_padded_regions(self):
        torch.manual_seed(42)
        cells = torch.arange(GRID_SIDE ** 2)
        starts = torch.stack((cells // GRID_SIDE, cells % GRID_SIDE), dim=1)
        stored_boxes = torch.cat((starts, starts + 1), dim=1).float()[None] / GRID_SIDE
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for image_id, count in (("1", 1), ("2", 2)):
                np.save(root / f"{image_id}.npy", {
                    "region_features": torch.randn(count, REGION_DIM).numpy(),
                    "region_boxes": np.tile([100, 0, 200, 50], (count, 1)),
                    "grid_features": torch.randn(len(cells), GRID_DIM).numpy(),
                    "grid_boxes": stored_boxes.numpy(),
                    "width": 200,
                    "height": 50,
                })
            data = CaptionImages({"1": ["màu xanh"], "2": ["màu xanh"]}, root,
                                 [*SPECIAL_TOKENS, "màu", "xanh"], include_grids=True)
            batch = collate([data[0], data[1]])
        regions, mask, _, _, boxes, grids, grid_boxes = batch
        torch.testing.assert_close(boxes[0, 0], torch.tensor([.5, 0., 1., 1.]))
        torch.testing.assert_close(grid_boxes[0, 1], torch.tensor([1., 0., 2., 1.]) / GRID_SIDE)
        model = DLCTCaptioner(6, 16, 4, 2, 1, 32, 0)
        loss = model.loss(*batch)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        layer = model.encoder.layers[0]
        for projection in (model.region_projection[0], model.encoder.grid_projection[0],
                           model.encoder.geometry, layer.region_cross_attention.query,
                           layer.grid_cross_attention.query):
            self.assertGreater(projection.weight.grad.norm().item(), 0)

        model.eval()
        with torch.inference_mode():
            memory, padding = model.encode_for_caption(regions, ~mask, boxes, grids, grid_boxes)
            changed = regions.clone()
            changed[~mask] = 100
            other = model.encode(changed, ~mask, boxes, grids, grid_boxes)
            torch.testing.assert_close(memory[~padding], other[~padding])
            torch.testing.assert_close(padding[:, :regions.shape[1]], ~mask)
            self.assertFalse(padding[:, regions.shape[1]:].any())
        sequences = model.generate(regions, mask, 2, 3, 1, 0.7, boxes, grids, grid_boxes)
        self.assertEqual(len(sequences), 2)


if __name__ == "__main__":
    unittest.main()
