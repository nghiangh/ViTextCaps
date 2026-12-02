"""Export SwinTextSpotter VinText OCR features in the ViTextCaps format."""

import argparse
from pathlib import Path
import sys
import time
from types import ModuleType
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F


FEATURE_DIM = 256
ALPHABET = "".join(map(chr, range(32, 127))) + "ˋˊ﹒ˀ˜ˇˆ˒‑"


def decode_words(sequence, patches):
    """Run the checkpoint's greedy recognizer over all selected words together."""
    encoded = sequence.seq_encoder(sequence.rescale(patches))
    count, _, height, width = encoded.shape
    rows, columns = torch.meshgrid(torch.arange(height, device=encoded.device),
                                   torch.arange(width, device=encoded.device), indexing="ij")
    x_position = sequence.x_onehot(columns).permute(2, 0, 1).expand(count, -1, -1, -1)
    y_position = sequence.y_onehot(rows).permute(2, 0, 1).expand(count, -1, -1, -1)
    context = torch.cat((encoded, x_position, y_position), dim=1).flatten(2).transpose(1, 2)

    decoder = sequence.seq_decoder
    hidden_weight, context_weight = decoder.attn.attn.weight.split(
        (decoder.hidden_size, context.shape[-1]), dim=1
    )
    context_projection = F.linear(context, context_weight, decoder.attn.attn.bias)
    hidden = patches.new_zeros(count, decoder.hidden_size)
    word = torch.zeros(count, device=encoded.device, dtype=torch.long)
    finished = torch.zeros_like(word, dtype=torch.bool)
    characters = []
    for _ in range(sequence.MAX_LENGTH):
        attention = (torch.tanh(context_projection + F.linear(hidden, hidden_weight)[:, None])
                     @ decoder.attn.v).softmax(dim=1)
        attended = attention[:, None].bmm(context).squeeze(1)
        embedded = decoder.word_linear(decoder.embedding(word))
        hidden = decoder.rnn(torch.cat((embedded, attended), dim=1), hidden)
        word = decoder.out(hidden).argmax(dim=1).masked_fill(finished, 0)
        finished |= word == 0
        characters.append(word)
        if finished.all():
            break
    return torch.stack(characters, dim=1).cpu().numpy()


class Spotter:
    def __init__(self, source, checkpoint, device, threshold):
        import torchvision

        sys.path.insert(0, str(source.resolve()))
        # The bundled Detectron2 imports rotated/CUDA operators that VinText never calls.
        sys.modules.setdefault("detectron2._C", ModuleType("detectron2._C"))
        if not hasattr(torch.ops.detectron2, "nms_rotated"):
            torch.ops.detectron2.nms_rotated = None
        if not hasattr(Image, "LINEAR"):
            Image.LINEAR = Image.Resampling.BILINEAR
        # The old torchvision version check parses only the first three characters.
        with patch.object(torchvision, "__version__", "0.99.0"):
            from detectron2.config import get_cfg
            from detectron2.data.transforms import ResizeShortestEdge
            from detectron2.utils.visualizer_vintext import decoder
            from projects.SWINTS.swints import SWINTS, add_SWINTS_config
            from projects.SWINTS.swints.util.box_ops import box_cxcywh_to_xyxy

        self.decode_text = decoder
        self.xyxy = box_cxcywh_to_xyxy
        self.threshold = threshold
        config = get_cfg()
        add_SWINTS_config(config)
        config.merge_from_file(str(source / "projects/SWINTS/configs/SWINTS-swin-finetune-vintext.yaml"))
        config.MODEL.SWINTS.PATH_COMPONENTS = str(source / config.MODEL.SWINTS.PATH_COMPONENTS)
        config.MODEL.DEVICE = str(device)
        self.resize = ResizeShortestEdge([config.INPUT.MIN_SIZE_TEST] * 2, config.INPUT.MAX_SIZE_TEST)
        self.model = SWINTS(config).eval()
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(weights.get("model", weights))
        self.proposals = self.model.head.extra_rec_feat
        self.model.head.extra_rec_feat = self.select_proposals
        self.sequence = self.model.head.rec_stage.seq_decoder
        self.sequence.forward = self.recognize
        self.model.head.rec_stage.register_forward_pre_hook(self.capture_detection_features)

    def select_proposals(self, *args, **kwargs):
        result = self.proposals(*args, **kwargs)
        scores, boxes = result[0][0], result[1][0]
        self.boxes = (boxes / self.image_scale).clamp(0, 1)
        self.keep = ((scores > self.threshold)
                     & (self.boxes[:, 2:] > self.boxes[:, :2]).all(dim=1))
        return result

    def capture_detection_features(self, _stage, inputs):
        self.detection = inputs[1].reshape(-1, FEATURE_DIM)[self.keep]

    def recognize(self, patches, *_targets):
        patches = patches[self.keep]
        self.recognition = patches.mean(dim=(2, 3))
        if not len(patches):
            return np.empty((0, 0), dtype=np.int64)
        return decode_words(self.sequence, patches)

    @torch.inference_mode()
    def extract(self, path):
        with Image.open(path) as image:
            pixels = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
        resized = self.resize.get_transform(pixels).apply_image(pixels)
        tensor = torch.from_numpy(np.ascontiguousarray(resized.transpose(2, 0, 1)))
        images, image_scales = self.model.preprocess_image([{"image": tensor}])
        self.image_scale = image_scales[0]
        backbone = self.model.backbone(images.tensor)
        features = [backbone[key] for key in self.model.in_features]
        boxes = self.xyxy(self.model.init_proposal_boxes.weight)[None] * image_scales[:, None]
        proposals = self.model.IFE(features) + self.model.pos_embeddings.weight[None]
        scores, _, _, words = self.model.head(
            features, boxes, proposals, mask_encoding=self.model.mask_encoding
        )
        texts = [
            self.decode_text("".join(ALPHABET[index - 1] for index in word
                                     if 0 < index <= len(ALPHABET)) or " ")
            for word in words.tolist()
        ]
        return {
            "det_features": self.detection.float().cpu().numpy(),
            "rec_features": self.recognition.float().cpu().numpy(),
            "scores": scores[0, self.keep].cpu().tolist(),
            "texts": texts,
            "boxes": self.boxes[self.keep].float().cpu().numpy(),
        }


def validate(record):
    count = len(record["texts"])
    for key, width in (("det_features", FEATURE_DIM), ("rec_features", FEATURE_DIM), ("boxes", 4)):
        array = record[key]
        if array.shape != (count, width) or array.dtype != np.float32 or not np.isfinite(array).all():
            raise ValueError(f"Invalid {key} array")
    if len(record["scores"]) != count or not np.isfinite(record["scores"]).all():
        raise ValueError("Scores do not match the OCR rows")
    if not all(isinstance(text, str) for text in record["texts"]):
        raise ValueError("Invalid OCR text")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Official SwinTextSpotter checkout")
    parser.add_argument("--checkpoint", required=True, type=Path, help="VinText weights")
    parser.add_argument("--images", type=Path, default=Path("images"))
    parser.add_argument("--output", type=Path, default=Path("swintextspotter"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threshold", type=float, default=0.30)
    parser.add_argument("--only", nargs="+", help="Image filenames for a sample run")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    images = ([args.images / filename for filename in args.only] if args.only
              else sorted(args.images.glob("*.jpg")))
    if not images or not all(image.is_file() for image in images):
        parser.error("No matching images")
    if args.output.resolve() == Path("swintextspotter-old").resolve():
        parser.error("Choose an output directory separate from the original OCR features")
    args.output.mkdir(parents=True, exist_ok=True)
    pending = [image for image in images if not (args.output / f"{image.stem}.npy").exists()]
    if not pending:
        print(f"All {len(images):,} feature files are present in {args.output}", flush=True)
        return
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("The upstream SwinTextSpotter recognition head requires CUDA")
    torch.cuda.set_device(0 if device.index is None else device.index)
    torch.set_num_threads(2)
    spotter = Spotter(args.source, args.checkpoint, device, args.threshold)
    start = time.monotonic()
    for index, image in enumerate(pending, 1):
        feature = spotter.extract(image)
        validate(feature)
        target = args.output / f"{image.stem}.npy"
        temporary = target.with_suffix(".pending")
        with temporary.open("wb") as stream:
            np.save(stream, feature)
        temporary.replace(target)
        if index == 1 or index % 100 == 0 or index == len(pending):
            print(f"Extracted {index:,}/{len(pending):,} OCR files in "
                  f"{time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
