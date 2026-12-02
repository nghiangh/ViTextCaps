import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from butd.data import BOS, EOS, PAD, REGION_DIM, SPECIAL_TOKENS, UNK, collate
from butd.ocr_data import word_bytes
from butd.transformer import TransformerCaptioner
from butd.unitnt import UniTNTCaptioner
from butd.unitnt_data import UniTNTCaptionImages


class UniTNTTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.backbone = TransformerCaptioner(8, 16, 4, 1, 2, 32, 0)
        self.model = UniTNTCaptioner(8, 16, 4, 1, 2, 32, 0, ocr_layers=1)
        self.model.load_backbone(self.backbone.state_dict())
        self.regions = torch.randn(2, 3, REGION_DIM)
        self.mask = torch.ones(2, 3, dtype=torch.bool)
        self.tokens = torch.tensor([[BOS, 4, 5, EOS], [BOS, 5, EOS, PAD]])
        self.ids = torch.tensor([[4, UNK], [PAD, PAD]])
        self.boxes = torch.tensor([[[0., 0., .3, .2], [.5, .6, 1., 1.]], [[0., 0., 0., 0.]] * 2])
        self.bytes = torch.stack((word_bytes(["biển", "đặc biệt"]), torch.zeros_like(word_bytes(["", ""]))))

    @torch.inference_mode()
    def test_backbone_initialization_preserves_the_ocr_free_captioner(self):
        self.model.eval()
        self.backbone.eval()
        for layer, fusion in zip(self.model.decoder.layers, self.model.ocr_fusion):
            torch.testing.assert_close(fusion.attention.in_proj_weight, layer.multihead_attn.in_proj_weight)
            self.assertEqual(fusion.gate.item(), 0)
        memory = self.model.encode(self.regions, ~self.mask)
        hidden = self.model.decode_with_ocr(self.tokens, memory, ~self.mask,
                                           *self.model.ocr_context(self.ids, self.boxes, self.bytes))
        expected = self.backbone.decode(self.tokens[1:], memory[1:], ~self.mask[1:], self.tokens[1:] == PAD)
        actual = hidden[1:, -self.tokens.shape[1]:]
        torch.testing.assert_close(actual[self.tokens[1:] != PAD], expected[self.tokens[1:] != PAD])

    def test_loss_trains_the_gate_and_layout_with_frozen_vision(self):
        self.model.train()
        self.assertFalse(self.model.encoder.training)
        batch = self.regions, self.mask, torch.arange(2), self.tokens, self.ids, self.boxes, self.bytes
        loss = self.model.loss(*batch)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(parameter.grad is None for parameter in self.model.encoder.parameters()))
        self.assertGreater(self.model.ocr_fusion[0].gate.grad.abs().item(), 0)
        self.model.zero_grad()
        with torch.no_grad():
            self.model.ocr_fusion[0].gate.fill_(1)
        self.model.loss(*batch).backward()
        self.assertGreater(self.model.ocr_encoder.coordinates[0].weight.grad.norm().item(), 0)
        self.assertGreater(self.model.ocr_encoder.spelling.weight.grad.norm().item(), 0)
        self.model.eval()
        self.assertEqual(len(self.model.generate(self.regions, self.mask, 2, 3, 1, 0.7,
                                                 self.ids, self.boxes, self.bytes)), 2)
        all_empty = (*batch[:4], self.ids.fill_(PAD), self.boxes, self.bytes)
        self.assertTrue(torch.isfinite(self.model.loss(*all_empty)))

    def test_dataset_orders_ocr_and_keeps_unknown_spelling(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            np.save(root / "1.npy", {"region_features": self.regions[0].numpy()})
            ocr = root / "ocr"
            ocr.mkdir()
            np.save(ocr / "1.npy", {
                "texts": ["ĐẶC", "BIỂN", "hiệu"],
                "scores": [0.98, 0.9, 0.8],
                "boxes": [[0.5, 0.5, 0.9, 0.6], [0.1, 0.1, 0.4, 0.2], [0.5, 0.1, 0.9, 0.2]],
            })
            dataset = UniTNTCaptionImages(
                {"1": ["biển hiệu"]}, root, [*SPECIAL_TOKENS, "biển", "hiệu"], 40,
                training=True, ocr_dir=ocr, max_ocr_tokens=3,
            )
            batch = collate([dataset[0]])
        self.assertEqual(batch[3][0].tolist(), [BOS, 4, 5, EOS])
        self.assertEqual(batch[4][0].tolist(), [4, 5, UNK])
        torch.testing.assert_close(batch[6][0], word_bytes(["biển", "hiệu", "đặc"]))


if __name__ == "__main__":
    unittest.main()
