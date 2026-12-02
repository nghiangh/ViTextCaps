import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from butd.data import BOS, EOS, REGION_DIM, SPECIAL_TOKENS, UNK, loader
from butd.m4c import M4CCaptioner
from butd.m4c_data import OCR_VISUAL_DIM, M4CCaptionImages
from train_butd import predict


class M4CCaptionerTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.ocr = root / "ocr"
        self.ocr.mkdir()
        self.regions = root
        self.vocab = [*SPECIAL_TOKENS, "biển", "hiệu"]
        self.model = M4CCaptioner(len(self.vocab), 16, 4, 2, 32, 0)

    def write_image(self, image_id, texts):
        np.save(self.regions / f"{image_id}.npy", {
            "region_features": torch.randn(2, REGION_DIM).numpy(),
            "region_boxes": np.array([[1, 1, 10, 20], [0, 0, 10, 20]]),
            "width": 10, "height": 20,
        })
        np.save(self.ocr / f"{image_id}.npy", {
            "det_features": torch.randn(len(texts), OCR_VISUAL_DIM).numpy(),
            "rec_features": torch.randn(len(texts), OCR_VISUAL_DIM).numpy(),
            "boxes": np.tile([0., 0., 1., 1.], (len(texts), 1)),
            "scores": np.linspace(0.95, 0.5, len(texts)), "texts": texts,
        })

    def test_copy_targets_cover_oov_words_and_duplicate_slots(self):
        self.write_image("1", ["BIỂN đặc", "ĐẶC"])
        self.write_image("2", [])
        dataset = M4CCaptionImages({"1": ["biển đặc lạ"], "2": ["hiệu"]}, self.regions,
                                   self.vocab, ocr_dir=self.ocr, max_ocr_tokens=50)
        batch = dataset.collate([dataset[0], dataset[1]])
        regions, mask, _, tokens, boxes, features, ocr_boxes, byte_ids, copies = batch
        self.assertEqual(tokens[0].tolist(), [BOS, 4, len(self.vocab) + 1, UNK, EOS])
        self.assertEqual(copies[0, 1].tolist(), [True, False, False])
        self.assertEqual(copies[0, 2].tolist(), [False, True, True])
        self.assertFalse(copies[1].any())
        torch.testing.assert_close(boxes[0, 0], torch.tensor([.1, .05, 1., 1.]))
        loss = self.model.loss(*batch)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(self.model.pointer_query.weight.grad.norm().item(), 0)
        self.assertGreater(self.model.byte_embedding.weight.grad.norm().item(), 0)

        self.model.eval()
        with torch.inference_mode():
            context = self.model.visual_context(regions, mask, boxes, features, ocr_boxes, byte_ids)
            original = self.model.decode(tokens, *context)
            changed = tokens.clone()
            changed[:, 2:] = EOS
            other = self.model.decode(changed, *context)
        torch.testing.assert_close(original[:, :2], other[:, :2])
        self.assertTrue(original[1, :, len(self.vocab):].isneginf().all())

    def test_prediction_renders_an_oov_copy_and_handles_empty_ocr(self):
        self.write_image("1", ["ĐẶC"])
        self.write_image("2", [])
        dataset = M4CCaptionImages({"1": ["đặc"], "2": ["biển"]}, self.regions,
                                   ocr_dir=self.ocr, max_ocr_tokens=50)
        with torch.no_grad():
            self.model.words.weight.zero_()
            self.model.vocab_bias.fill_(-5)
            self.model.vocab_bias[EOS] = 2
            self.model.vocab_bias[4] = 1
            for projection in (self.model.pointer_query, self.model.pointer_key):
                projection.weight.zero_()
                projection.bias.fill_(2)
        device = torch.device("cpu")
        result = predict(self.model, loader(dataset, 2, 0, device), self.vocab, device, 2, 3)
        self.assertEqual(result, {"1": ["đặc"], "2": ["biển"]})

    def test_copy_only_vocabulary_with_an_empty_ocr_image(self):
        self.write_image("1", ["đặc"])
        self.write_image("2", [])
        dataset = M4CCaptionImages({"1": ["đặc"], "2": ["biển"]}, self.regions,
                                   ocr_dir=self.ocr, max_ocr_tokens=50)
        model = M4CCaptioner(len(SPECIAL_TOKENS), 16, 4, 2, 32, 0)
        device = torch.device("cpu")
        result = predict(model, loader(dataset, 2, 0, device), SPECIAL_TOKENS, device, 2, 2, 2)
        self.assertEqual(result, {"1": ["đặc đặc"], "2": [""]})


if __name__ == "__main__":
    unittest.main()
