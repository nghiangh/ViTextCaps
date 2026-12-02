import unittest

import torch

from butd.aoa import AoACaptioner, AttentionOnAttention
from butd.data import BOS, EOS, PAD, REGION_DIM, UNK


class AoACaptionerTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(21)
        self.model = AoACaptioner(vocab_size=8, d_model=16, heads=4, refiner_layers=2, dropout=0)
        self.regions = torch.randn(2, 3, REGION_DIM)
        self.mask = torch.tensor([[True, True, False], [True, True, True]])

    def test_aoa_gate_multiplies_information_by_sigmoid(self):
        gate = AttentionOnAttention(1)
        with torch.no_grad():
            gate.projection.weight.copy_(torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
            gate.projection.bias.zero_()
        result = gate(torch.tensor([[2.0]]), torch.tensor([[1.0]]))
        torch.testing.assert_close(result, 3 * torch.sigmoid(torch.ones(1, 1)))

    def test_loss_trains_refiner_and_decoder_gates(self):
        tokens = torch.tensor([[BOS, 4, 5, EOS], [BOS, 6, EOS, PAD], [BOS, 7, EOS, PAD]])
        loss = self.model.loss(self.regions, self.mask, torch.tensor([0, 0, 1]), tokens)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        gates = [layer.aoa for layer in self.model.refiner] + [self.model.decoder_aoa]
        for gate in gates:
            self.assertGreater(gate.projection.weight.grad.norm().item(), 0)

    @torch.inference_mode()
    def test_padding_does_not_change_decoder_context(self):
        self.model.eval()
        state = self.model.initial_state(self.regions, 2)
        embedding = self.model.embedding(torch.full((2,), BOS))
        original = self.model.step(embedding, state, self.model.encode(self.regions, self.mask))
        modified = self.regions.clone()
        modified[~self.mask] = 100
        actual = self.model.step(embedding, state, self.model.encode(modified, self.mask))
        torch.testing.assert_close(actual[2], original[2])

        captions = self.model.generate(self.regions, self.mask, beam_size=3, max_words=4, min_words=2)
        self.assertEqual(len(captions), len(self.regions))
        self.assertTrue(all(len(tokens) >= 2 and min(tokens[:2]) > UNK for tokens in captions))


if __name__ == "__main__":
    unittest.main()
