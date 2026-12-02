import unittest

import torch

from butd.data import BOS, EOS, PAD, REGION_DIM, SPECIAL_TOKENS
from butd.m4c_data import OCR_FEATURE_DIM
from butd.mmasr import MMASRCaptioner, relative_directions
from butd.ocr_data import word_bytes
from train_butd import predict


class MMASRTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.vocab = [*SPECIAL_TOKENS, "biển", "hiệu"]
        self.model = MMASRCaptioner(len(self.vocab), 16, 0)
        self.regions = torch.randn(2, 3, REGION_DIM)
        self.mask = torch.tensor([[True, True, False], [True, True, True]])
        self.boxes = torch.zeros(2, 3, 4)
        self.features = torch.randn(2, 3, OCR_FEATURE_DIM)
        self.ocr_boxes = torch.tensor([[[0., 0., .1, .1], [.4, 0., .5, .1], [0., .4, .1, .5]],
                                       [[0., 0., 0., 0.]] * 3])
        spelling = word_bytes(["ĐẶC", "biển", "sản"])
        self.byte_ids = torch.stack((spelling, torch.zeros_like(spelling)))

    def test_direction_bias_is_conditioned_on_the_previous_copy(self):
        directions = relative_directions(self.ocr_boxes)
        torch.testing.assert_close(directions[0, 0, 1:], torch.eye(2))
        torch.testing.assert_close(directions[0, 1, 0], torch.tensor([-1., 0.]))
        visual = self.model.encode(self.regions, self.mask, self.boxes, self.features,
                                   self.ocr_boxes, self.byte_ids)
        neutral = (*visual[:-1], torch.zeros_like(visual[-1]))
        state = self.model.initial_state(self.regions, 2)
        previous = torch.tensor([len(self.vocab), BOS])
        scores, _ = self.model.step(previous, state, visual)
        baseline, _ = self.model.step(previous, state, neutral)
        torch.testing.assert_close(scores[0, len(self.vocab):] - baseline[0, len(self.vocab):],
                                   visual[-1][0, 0])
        self.assertTrue(scores[1, len(self.vocab):].isneginf().all())
        previous.fill_(BOS)
        scores, _ = self.model.step(previous, state, visual)
        baseline, _ = self.model.step(previous, state, neutral)
        torch.testing.assert_close(scores, baseline)

    def test_caption_loss_trains_both_attentions_and_all_three_lstm_layers(self):
        tokens = torch.tensor([[BOS, 4, len(self.vocab) + 2, EOS], [BOS, 5, EOS, PAD]])
        targets = torch.zeros(2, 4, 3, dtype=torch.bool)
        targets[0, 1, 1] = targets[0, 2, 2] = True
        loss = self.model.loss(self.regions, self.mask, torch.arange(2), tokens, self.boxes,
                               self.features, self.ocr_boxes, self.byte_ids, targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for layer in (self.model.attention_lstm, self.model.visual_lstm, self.model.language_lstm):
            self.assertGreater(layer.weight_ih.grad.norm().item(), 0)
        for layer in (self.model.object_attention.score, self.model.ocr_attention.score,
                      self.model.angle[0], self.model.byte_conv):
            self.assertGreater(layer.weight.grad.norm().item(), 0)

    def test_beam_search_renders_an_oov_copy_and_falls_back_on_empty_ocr(self):
        self.byte_ids[0, 1:].zero_()
        with torch.no_grad():
            self.model.output.weight.zero_()
            self.model.output.bias.fill_(-5)
            self.model.output.bias[EOS] = -1
            self.model.output.bias[4] = -2
            self.model.pointer.score.weight.zero_()
        batch = (("1", "2"), self.regions, self.mask, self.boxes, self.features, self.ocr_boxes,
                 self.byte_ids, (("đặc",), ()))
        result = predict(self.model, [batch], self.vocab, torch.device("cpu"), 2, 3)
        self.assertEqual(result, {"1": ["đặc"], "2": ["biển"]})


if __name__ == "__main__":
    unittest.main()
