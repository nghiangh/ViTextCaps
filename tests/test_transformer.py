import unittest

import torch

from butd.data import BOS, EOS, PAD, REGION_DIM, UNK
from butd.transformer import TransformerCaptioner


class TransformerCaptionerTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = TransformerCaptioner(
            vocab_size=8, d_model=9, heads=3, encoder_layers=1, decoder_layers=1,
            feedforward_size=18, dropout=0,
        ).eval()
        self.regions = torch.randn(2, 3, REGION_DIM)
        self.mask = torch.tensor([[True, True, False], [True, True, True]])

    def test_decoder_cannot_see_future_tokens(self):
        memory = self.model.encode(self.regions, ~self.mask)
        tokens = torch.tensor([[BOS, 4, 5], [BOS, 6, 7]])
        first = self.model.decode(tokens, memory, ~self.mask)
        tokens[:, -1] = EOS
        second = self.model.decode(tokens, memory, ~self.mask)
        torch.testing.assert_close(first[:, :-1], second[:, :-1])

    def test_loss_ignores_padding_and_supports_multiple_captions(self):
        image_index = torch.tensor([0, 0, 1])
        tokens = torch.tensor([[BOS, 4, EOS, PAD], [BOS, 5, 6, EOS], [BOS, 7, EOS, PAD]])
        loss = self.model.loss(self.regions, self.mask, image_index, tokens)
        loss.backward()
        self.assertTrue(torch.isfinite(self.model.region_projection[0].weight.grad).all())

        changed_regions = self.regions.clone()
        changed_regions[~self.mask] = 200
        padded_tokens = torch.nn.functional.pad(tokens, (0, 2), value=PAD)
        padded_loss = self.model.loss(changed_regions, self.mask, image_index, padded_tokens)
        torch.testing.assert_close(loss, padded_loss)

    def test_generation_respects_minimum_caption_length(self):
        sequences = self.model.generate(self.regions, self.mask, beam_size=3,
                                        max_words=4, min_words=2)
        self.assertEqual(len(sequences), len(self.regions))
        for sequence in sequences:
            self.assertGreaterEqual(len(sequence), 2)
            self.assertLessEqual(len(sequence), 4)
            self.assertTrue(all(token > UNK for token in sequence[:2]))


if __name__ == "__main__":
    unittest.main()
