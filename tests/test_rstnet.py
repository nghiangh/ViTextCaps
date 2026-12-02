import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from butd.data import BOS, EOS, GRID_DIM, SPECIAL_TOKENS, CaptionImages, collate
from butd.rstnet import AdaptiveAttention, RSTNetCaptioner


class RSTNetTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = RSTNetCaptioner(
            vocab_size=8, d_model=16, heads=4, encoder_layers=1, decoder_layers=1,
            feedforward_size=24, dropout=0, language_layers=1,
        )
        self.grids = torch.randn(1, 3, GRID_DIM)
        self.boxes = torch.tensor([[[0., 0., .5, .5], [0., .5, .5, 1.], [.5, 0., 1., .5]]])

    def test_grid_feature_loading_and_caption_gradients(self):
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            np.save(root / "1.npy", {
                "grid_features": self.grids[0].numpy(), "grid_boxes": self.boxes.numpy(),
            })
            data = CaptionImages({"1": ["màu xanh"]}, root, [*SPECIAL_TOKENS, "màu", "xanh"],
                                 include_boxes=True, use_grids=True)
            batch = collate([data[0]])
        torch.testing.assert_close(batch[0], self.grids)
        torch.testing.assert_close(batch[-1], self.boxes)
        self.model.train()
        self.assertFalse(self.model.language.training)
        loss = self.model.loss(*batch)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(self.model.adaptive_attention.query.weight.grad.norm().item(), 0)
        self.assertGreater(self.model.encoder.layers[0].geometry[0].weight.grad.norm().item(), 0)
        self.assertTrue(all(p.grad is None for p in self.model.language.parameters()))

    @torch.inference_mode()
    def test_text_branch_and_caption_decoder_are_causal(self):
        self.model.eval()
        padding = torch.zeros(1, 3, dtype=torch.bool)
        memory = self.model.encode(self.grids, padding, self.boxes)
        tokens = torch.tensor([[BOS, 4, 5]])
        original = self.model.decode(tokens, memory, padding)
        prefix = self.model.decode(tokens[:, :2], memory, padding)
        tokens[:, -1] = EOS
        changed = self.model.decode(tokens, memory, padding)
        torch.testing.assert_close(original[:, :2], prefix)
        torch.testing.assert_close(original[:, :2], changed[:, :2])

    def test_adaptive_attention_can_use_current_language_without_visual_keys(self):
        attention = AdaptiveAttention(4, 2, 0)
        with torch.no_grad():
            for projection in (attention.query, attention.key, attention.value, attention.projection):
                projection.weight.copy_(torch.eye(4))
                projection.bias.zero_()
        language = torch.randn(1, 2, 4)
        output = attention(torch.randn_like(language), torch.randn(1, 3, 4), language,
                           torch.ones(1, 3, dtype=torch.bool))
        torch.testing.assert_close(output, language)


if __name__ == "__main__":
    unittest.main()
