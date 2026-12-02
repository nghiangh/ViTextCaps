"""Separate and Locate adapted to Vietnamese image captioning."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers.modeling_outputs import BaseModelOutput
from transformers.models.t5.modeling_t5 import T5Attention, T5LayerNorm

from .data import REGION_DIM
from .m4c_data import OCR_VISUAL_DIM


def spatial_circle_distances(boxes):
    """Measure Euclidean distance between box centers on SaL's 11×11 grid."""
    centers = (boxes[..., :2] + boxes[..., 2:]) * 0.5
    cells = (centers.clamp(0, 1) * 11).long().clamp_max(10)
    delta = cells[:, :, None] - cells[:, None, :]
    return (delta.float().norm(dim=-1) * 2).long()


class SpatialCircleAttention(T5Attention):
    """Apply the spatial bias in the first encoder block, as in the SaL reference."""

    def forward(self, hidden_states, mask=None, key_value_states=None, position_bias=None,
                past_key_values=None, *, spatial_bias=None, **kwargs):
        if spatial_bias is None:
            return super().forward(hidden_states, mask, key_value_states, position_bias,
                                   past_key_values, **kwargs)
        count = hidden_states.shape[1]
        relative_bias = self.compute_bias(count, count, device=hidden_states.device)
        outputs, _, weights = super().forward(
            hidden_states, mask, key_value_states, relative_bias + spatial_bias, past_key_values, **kwargs,
        )
        return outputs, relative_bias, weights


def feature_projection(inputs, width, eps):
    return nn.Sequential(nn.Linear(inputs, width), T5LayerNorm(width, eps=eps))


class SaLCaptioner(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        config = backbone.config
        attention_slot = backbone.encoder.block[0].layer[0]
        original = attention_slot.SelfAttention
        attention = SpatialCircleAttention(original.config, has_relative_attention_bias=True, layer_idx=0)
        attention.load_state_dict(original.state_dict())
        attention_slot.SelfAttention = attention
        width, eps = config.d_model, config.layer_norm_epsilon
        self.object_appearance = feature_projection(REGION_DIM, width, eps)
        self.object_layout = feature_projection(4, width, eps)
        self.ocr_appearance = feature_projection(2 * OCR_VISUAL_DIM, width, eps)
        self.ocr_layout = feature_projection(4, width, eps)
        self.modality = nn.Embedding(3, width)
        self.separator = nn.Parameter(torch.empty(width))
        nn.init.normal_(self.separator, std=0.02)
        self.circle_bias = nn.Embedding(32, config.num_heads)
        nn.init.zeros_(self.circle_bias.weight)

    def encode(self, regions, region_mask, region_boxes, object_ids, object_word_mask,
               ocr_features, ocr_boxes, ocr_ids, ocr_sources, separators, prompt_ids):
        embed = self.backbone.get_input_embeddings()
        word_weights = object_word_mask[..., None]
        labels = (embed(object_ids) * word_weights).sum(dim=-2) / word_weights.sum(dim=-2).clamp_min(1)
        objects = self.object_appearance(regions) + self.object_layout(region_boxes) + labels
        objects = objects + self.modality.weight[2]
        prompt = embed(prompt_ids) + self.modality.weight[0]

        ocr_mask = ocr_sources >= 0
        sources = ocr_sources.clamp_min(0)
        batch = torch.arange(regions.shape[0], device=regions.device)[:, None]
        text = torch.where(separators[..., None], self.separator, embed(ocr_ids))
        ocr = text + self.ocr_appearance(ocr_features)[batch, sources]
        ocr = ocr + self.ocr_layout(ocr_boxes)[batch, sources] + self.modality.weight[1]

        distances = spatial_circle_distances(ocr_boxes[batch, sources])
        spatial_bias = self.circle_bias(distances).permute(0, 3, 1, 2)
        spatial_bias = spatial_bias.masked_fill(~(ocr_mask[:, None, :, None] & ocr_mask[:, None, None]), 0)
        pad = (prompt.shape[1], objects.shape[1])
        spatial_bias = F.pad(spatial_bias, (*pad, *pad))

        hidden = torch.cat((prompt, ocr, objects), dim=1)
        mask = torch.cat((torch.ones_like(prompt_ids, dtype=torch.bool), ocr_mask, region_mask), dim=1)
        encoded = self.backbone.encoder(inputs_embeds=hidden, attention_mask=mask,
                                        spatial_bias=spatial_bias)
        return encoded, mask

    def loss(self, visual, image_index, labels):
        encoded, mask = self.encode(**visual)
        memory = BaseModelOutput(last_hidden_state=encoded.last_hidden_state[image_index])
        return self.backbone(encoder_outputs=memory, attention_mask=mask[image_index],
                             labels=labels, use_cache=False).loss

    @torch.inference_mode()
    def generate(self, visual, beam_size, max_tokens):
        encoded, mask = self.encode(**visual)
        return self.backbone.generate(encoder_outputs=encoded, attention_mask=mask,
                                      num_beams=beam_size, min_new_tokens=1, max_new_tokens=max_tokens)
