import unittest

import torch

from butd.data import BOS, EOS, GRID_DIM, GRID_SIDE, PAD
from butd.mdsanet import DistanceSensitiveAttention, MDSANetCaptioner, grid_distances


class MDSANetTest(unittest.TestCase):
    def test_distance_weights_use_two_dimensional_grid_positions(self):
        distances = grid_distances()
        self.assertEqual(distances[0, -1].item(), 2 * (GRID_SIDE - 1))
        self.assertEqual(distances[GRID_SIDE - 1, GRID_SIDE].item(), GRID_SIDE)
        torch.testing.assert_close(distances, distances.T)

        attention = DistanceSensitiveAttention(16, 2, 0)
        with torch.no_grad():
            attention.distance_slope[1] = -1
        weights = attention.distance_weights(distances)
        torch.testing.assert_close(weights[0], 2 * distances.float().sigmoid())
        torch.testing.assert_close(weights[1], 2 * (-distances.float()).sigmoid())

    def test_caption_loss_trains_all_attention_branches_and_masks_padded_grids(self):
        torch.manual_seed(42)
        model = MDSANetCaptioner(8, 16, 4, 2, 1, 32, 0, branch_dropout=0)
        grids = torch.randn(2, GRID_SIDE ** 2, GRID_DIM)
        mask = torch.ones(grids.shape[:2], dtype=torch.bool)
        mask[0, -5:] = False
        tokens = torch.tensor([[BOS, 4, EOS, PAD], [BOS, 5, 6, EOS]])
        loss = model.loss(grids, mask, torch.arange(2), tokens)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for layer in model.encoder.layers:
            self.assertEqual(len(layer.branches), 3)
            for branch in layer.branches:
                self.assertGreater(branch.qkv.weight.grad.norm().item(), 0)
                self.assertGreater(branch.distance_slope.grad.norm().item(), 0)
                self.assertGreater(branch.distance_offset.grad.norm().item(), 0)

        model.eval()
        with torch.inference_mode():
            changed = grids.clone()
            changed[~mask] = 100
            torch.testing.assert_close(model.encode(grids, ~mask)[mask],
                                       model.encode(changed, ~mask)[mask])
        self.assertEqual(len(model.generate(grids, mask, 2, 4, 1)), 2)


if __name__ == "__main__":
    unittest.main()
