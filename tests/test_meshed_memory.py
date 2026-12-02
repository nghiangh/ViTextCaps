import unittest

import torch

from butd.data import BOS, EOS, PAD, REGION_DIM
from butd.meshed_memory import MeshedMemoryCaptioner


class MeshedMemoryTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.model = MeshedMemoryCaptioner(
            vocab_size=8, d_model=16, heads=4, encoder_layers=3, decoder_layers=2,
            feedforward_size=24, dropout=0, memory_slots=5,
        )
        self.regions = torch.randn(2, 3, REGION_DIM)
        self.mask = torch.tensor([[True, True, False], [True, True, True]])

    def test_memory_keys_values_and_mesh_gates_receive_gradients(self):
        tokens = torch.tensor([[BOS, 4, EOS, PAD], [BOS, 5, 6, EOS], [BOS, 7, EOS, PAD]])
        loss = self.model.loss(self.regions, self.mask, torch.tensor([0, 0, 1]), tokens)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for layer in self.model.encoder:
            self.assertGreater(layer.attention.memory_keys.grad.norm().item(), 0)
            self.assertGreater(layer.attention.memory_values.grad.norm().item(), 0)
        for layer in self.model.decoder:
            for gate in layer.gates:
                self.assertGreater(gate.weight.grad.norm().item(), 0)

    @torch.inference_mode()
    def test_meshed_decoder_uses_all_levels_and_respects_padding_and_causality(self):
        self.model.eval()
        padding = ~self.mask
        memory = self.model.encode(self.regions, padding)
        self.assertEqual(memory.shape, (2, 3, 3, 16))
        tokens = torch.tensor([[BOS, 4, 5], [BOS, 6, 7]])
        original = self.model.decode(tokens, memory, padding)

        padded_regions = self.regions.clone()
        padded_regions[padding] = 100
        padded_memory = self.model.encode(padded_regions, padding)
        tokens[:, -1] = EOS
        decoded = self.model.decode(tokens, padded_memory, padding)
        torch.testing.assert_close(decoded[:, :-1], original[:, :-1])

        for index in range(memory.shape[1]):
            changed = memory.clone()
            changed[:, index] = -changed[:, index]
            decoded = self.model.decode(tokens, changed, padding)
            self.assertFalse(torch.allclose(decoded[:, :-1], original[:, :-1]))


if __name__ == "__main__":
    unittest.main()
