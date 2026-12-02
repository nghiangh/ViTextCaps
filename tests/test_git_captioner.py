import importlib.util
import unittest
from tempfile import TemporaryDirectory

import torch


@unittest.skipUnless(importlib.util.find_spec("transformers"), "Requires Transformers")
class GitCaptionerTest(unittest.TestCase):
    def test_wordpiece_keeps_old_ids_and_round_trips_vietnamese(self):
        from transformers import AutoTokenizer, BertTokenizer

        from train_git import extend_tokenizer

        tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "duong", "pho"]
        tokenizer = BertTokenizer(vocab=dict(zip(tokens, range(len(tokens)))))
        original = tokenizer.get_vocab()
        self.assertGreater(extend_tokenizer(tokenizer, {"1": ["đường phố"]}, 1), 0)
        self.assertTrue(all(tokenizer.convert_tokens_to_ids(piece) == index
                            for piece, index in original.items()))
        sentence = "đường phố ễnh ương"
        ids = tokenizer(sentence).input_ids
        self.assertNotIn(tokenizer.unk_token_id, ids)
        self.assertEqual(tokenizer.decode(ids, skip_special_tokens=True), sentence)
        with TemporaryDirectory() as directory:
            tokenizer.save_pretrained(directory)
            restored = AutoTokenizer.from_pretrained(directory)
            self.assertEqual(restored(sentence).input_ids, ids)

    def test_text_only_logits_match_git_training_loss(self):
        from transformers import GitConfig, GitForCausalLM, GitVisionConfig

        from train_git import caption_loss

        vision = GitVisionConfig(hidden_size=16, intermediate_size=24, num_hidden_layers=1,
                                 num_attention_heads=2, image_size=16, patch_size=8)
        model = GitForCausalLM(GitConfig(
            vision_config=vision, vocab_size=12, hidden_size=16, intermediate_size=24,
            num_hidden_layers=1, num_attention_heads=2, bos_token_id=1, eos_token_id=2,
        )).eval()
        ids = torch.tensor([[1, 5, 6, 2], [1, 8, 2, 0]])
        inputs = {
            "input_ids": ids, "attention_mask": ids.ne(0).long(),
            "labels": ids.masked_fill(ids == 0, -100), "pixel_values": torch.randn(2, 3, 16, 16),
        }
        expected = model(**inputs).loss
        torch.testing.assert_close(caption_loss(model, inputs), expected)


if __name__ == "__main__":
    unittest.main()
