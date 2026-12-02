import importlib.util
import unittest

import torch

from butd.data import REGION_DIM
from butd.m4c_data import OCR_VISUAL_DIM


@unittest.skipUnless(importlib.util.find_spec("transformers"), "Requires Transformers")
class SaLCaptionerTest(unittest.TestCase):
    def test_spatial_circle_distances_quantize_box_centers(self):
        from butd.sal_captioner import spatial_circle_distances

        centers = torch.tensor([[[0., 0.], [1 / 11, 1 / 11], [3 / 11, 4 / 11], [1., 1.]]])
        distances = spatial_circle_distances(torch.cat((centers, centers), dim=-1))
        self.assertEqual(distances[0, 0].tolist(), [0, 2, 10, 28])
        torch.testing.assert_close(distances, distances.transpose(-1, -2))

    def test_context_separators_and_spatial_bias_train_with_empty_ocr_in_batch(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from tokenizers.processors import TemplateProcessing
        from transformers import PreTrainedTokenizerFast, T5Config, T5ForConditionalGeneration

        from butd.sal_captioner import SaLCaptioner
        from butd.sal_data import SaLBatch

        torch.manual_seed(42)
        vocab = ["<pad>", "</s>", "<unk>", "việt", "nam", "hiệu", "biển", "mô", "tả", "ảnh", ":"]
        backend = Tokenizer(WordLevel(dict(zip(vocab, range(len(vocab)))), unk_token="<unk>"))
        backend.pre_tokenizer = Whitespace()
        backend.post_processor = TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 1)])
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>",
                                            eos_token="</s>", unk_token="<unk>")
        collate = SaLBatch(tokenizer, max_ocr_tokens=5, max_caption_tokens=12)
        examples = [
            ("1", torch.randn(2, REGION_DIM), torch.zeros(2, 4), ["biển", ""],
             ["việt nam", "hiệu"], torch.randn(2, 2 * OCR_VISUAL_DIM),
             torch.tensor([[.1, .1, .2, .2], [.6, .6, .8, .8]]), ["biển hiệu", "việt nam"]),
            ("2", torch.randn(1, REGION_DIM), torch.zeros(1, 4), [""], [],
             torch.zeros(1, 2 * OCR_VISUAL_DIM), torch.zeros(1, 4), ["biển"]),
        ]
        _, visual, image_index, labels = collate(examples)
        self.assertTrue(visual["prompt_ids"].is_contiguous())
        self.assertEqual(visual["separators"][0].tolist(), [False, False, True, False, True])
        self.assertEqual(visual["ocr_sources"][0].tolist(), [0, 0, 0, 1, 1])
        self.assertTrue((visual["ocr_sources"][1] == -1).all())
        self.assertEqual(image_index.tolist(), [0, 0, 1])
        self.assertEqual(labels[2].tolist(), [6, 1, -100])
        config = T5Config(vocab_size=len(vocab), d_model=24, d_ff=32, d_kv=8, num_heads=3,
                          num_layers=2, num_decoder_layers=1, decoder_start_token_id=0)
        model = SaLCaptioner(T5ForConditionalGeneration(config))
        loss = model.loss(visual, image_index, labels)
        loss.backward()
        self.assertTrue(loss.isfinite())
        self.assertGreater(model.separator.grad.norm().item(), 0)
        self.assertGreater(model.circle_bias.weight.grad.norm().item(), 0)
        model.eval()
        self.assertEqual(model.generate(visual, beam_size=2, max_tokens=3).shape[0], 2)


if __name__ == "__main__":
    unittest.main()
