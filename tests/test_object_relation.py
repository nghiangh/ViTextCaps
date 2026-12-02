import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from butd.data import REGION_DIM, SPECIAL_TOKENS, CaptionImages, collate
from butd.object_relation import ObjectRelationCaptioner


class ObjectRelationTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = ObjectRelationCaptioner(
            vocab_size=8, d_model=16, heads=4, encoder_layers=2, decoder_layers=1,
            feedforward_size=24, dropout=0,
        )
        self.regions = torch.randn(1, 3, REGION_DIM)
        self.boxes = torch.tensor([[[10., 20., 30., 40.], [0., 1., 7., 9.], [0., 0., 0., 0.]]])
        self.mask = torch.tensor([[True, True, False]])

    def test_geometry_and_appearance_stay_aligned(self):
        with TemporaryDirectory() as scratch:
            features = Path(scratch)
            references = {"1": ["màu", "xanh"], "2": ["xanh"]}
            for image, count in (("1", 2), ("2", 1)):
                np.save(features / f"{image}.npy", {
                    "region_features": self.regions[0, :count].numpy(),
                    "region_boxes": self.boxes[0, :count].numpy(),
                })
            dataset = CaptionImages(references, features, [*SPECIAL_TOKENS, "màu", "xanh"],
                                    include_boxes=True)
            regions, mask, image_index, tokens, boxes = collate([dataset[0], dataset[1]])

        self.assertEqual(mask.tolist(), [[True, True], [True, False]])
        self.assertEqual(image_index.tolist(), [0, 0, 1])
        self.assertEqual(tokens.shape, (3, 3))
        torch.testing.assert_close(boxes[0], self.boxes[0, :2])
        torch.testing.assert_close(boxes[1, 1], torch.zeros(4))
        loss = self.model.loss(regions, mask, image_index, tokens, boxes)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for layer in self.model.encoder.layers:
            self.assertGreater(layer.geometry.weight.grad.norm().item(), 0)

    @torch.inference_mode()
    def test_spatial_relations_cover_real_regions_and_ignore_padding(self):
        self.model.eval()
        padding = ~self.mask
        memory = self.model.encode(self.regions, padding, self.boxes)

        padded_boxes = self.boxes.clone()
        padded_boxes[padding] = torch.tensor([20., 40., 100., 200.])
        padded_regions = self.regions.clone()
        padded_regions[padding] = 100
        torch.testing.assert_close(self.model.encode(padded_regions, padding, padded_boxes)[self.mask],
                                   memory[self.mask])

        indices = [1, 0, 2]
        permuted = self.model.encode(self.regions[:, indices], padding[:, indices],
                                     self.boxes[:, indices])
        torch.testing.assert_close(permuted[:, :2], memory[:, indices][:, :2])

        moved = self.boxes.clone()
        moved[0, 1] += 70
        changed = self.model.encode(self.regions, padding, moved)
        self.assertFalse(torch.allclose(changed[self.mask], memory[self.mask]))


if __name__ == "__main__":
    unittest.main()
