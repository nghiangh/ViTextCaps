import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from butd.cnmt import CNMTCaptioner, merge_copy_scores, suppress_repetition
from butd.data import BOS, EOS, PAD, REGION_DIM, SPECIAL_TOKENS, loader
from butd.m4c_data import CNMTCaptionImages, OCR_VISUAL_DIM
from train_butd import predict


class CNMTTest(unittest.TestCase):
    def test_merge_sums_matching_copies_and_leaves_invalid_slots_masked(self):
        vocab_size = 6
        fixed = torch.tensor([[[0., 1., 2., 3., 4., 5.]]])
        copies = torch.tensor([[[.1, .2, .3, -torch.inf]]])
        aliases = torch.tensor([[5, 5, 8, PAD]])
        merged = merge_copy_scores(torch.cat((fixed, copies), dim=-1), aliases, vocab_size)
        expected = fixed.clone()
        expected[..., 5] += .3
        torch.testing.assert_close(merged, torch.cat((expected, copies), dim=-1))

    def test_mask_covers_all_aliases_across_history_and_exempts_common_words(self):
        vocab_size = 7
        aliases = torch.tensor([[4, 5, 5, 10, 10, PAD]])
        scores = torch.zeros(1, vocab_size + aliases.shape[-1])
        masked = suppress_repetition(scores, torch.tensor([[BOS, 8, 11, 7, 6]]), aliases,
                                      vocab_size, common_words=1)
        self.assertEqual(masked[0].isneginf().nonzero().flatten().tolist(), [5, 6, 8, 9, 10, 11])

    def test_caption_model_trains_confidence_and_decodes_mixed_ocr_batches(self):
        torch.manual_seed(42)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            ocr_dir = root / "ocr"
            ocr_dir.mkdir()
            for image_id, words in (("1", ["HIỆU", "ĐẶC", "đặc"]), ("2", [])):
                np.save(root / f"{image_id}.npy", {
                    "region_features": torch.randn(2, REGION_DIM).numpy(),
                    "region_boxes": np.array([[0., 0., 10., 10.], [1., 1., 9., 9.]]),
                    "width": 10, "height": 10,
                })
                np.save(ocr_dir / f"{image_id}.npy", {
                    "texts": words, "scores": np.linspace(.9, .5, len(words)),
                    "det_features": torch.randn(len(words), OCR_VISUAL_DIM).numpy(),
                    "rec_features": torch.randn(len(words), OCR_VISUAL_DIM).numpy(),
                    "boxes": np.tile([0., 0., 1., 1.], (len(words), 1)),
                })
            vocab = [*SPECIAL_TOKENS, "biển", "hiệu"]
            refs = {"1": ["hiệu đặc"], "2": ["biển"]}
            options = dict(ocr_dir=ocr_dir, max_ocr_tokens=50)
            dataset = CNMTCaptionImages(refs, root, vocab, 8, training=True, **options)
            device = torch.device("cpu")
            batch, = loader(dataset, 2, 0, device)
            torch.testing.assert_close(batch[-2], torch.tensor([[5, 7, 7], [PAD, PAD, PAD]]))
            model = CNMTCaptioner(len(vocab), 16, 4, 2, 32, 0, common_words=1)
            loss = model.loss(*batch)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(model.confidence[0].weight.grad.norm().item(), 0)
            testing = CNMTCaptionImages(refs, root, vocab, 8, training=False, **options)
            with torch.no_grad():
                model.words.weight.zero_()
                model.pointer_query.weight.zero_()
                model.pointer_key.weight.zero_()
                model.pointer_query.bias.fill_(1)
                model.pointer_key.bias.fill_(1)
                model.vocab_bias.fill_(-9)
                model.vocab_bias[EOS] = 0
                model.vocab_bias[4] = -1
            output = predict(model, loader(testing, 2, 0, device), vocab, device, 2, 4)
            self.assertEqual(output["1"], ["đặc hiệu"])
            self.assertEqual(output["2"], ["biển"])


if __name__ == "__main__":
    unittest.main()
