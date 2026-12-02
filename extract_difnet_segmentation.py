"""Export image-aligned semantic class grids for the DIFNet baseline."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F
from torchvision import transforms
from torchvision.models.segmentation import DeepLabV3_ResNet101_Weights, deeplabv3_resnet101

from butd.data import GRID_SIDE, SEGMENTATION_DIM


def pool_semantic_map(labels, num_classes):
    classes = torch.arange(num_classes, device=labels.device)
    masks = (labels == classes[:, None, None]).float()
    pooled = F.adaptive_avg_pool2d(masks, (GRID_SIDE, GRID_SIDE))
    return pooled.flatten(1).T.contiguous()


@torch.inference_mode()
def extract(model, preprocess, path, device):
    with Image.open(path) as image:
        pixels = preprocess(ImageOps.exif_transpose(image).convert("RGB"))
    labels = model(pixels[None].to(device))["out"][0].argmax(dim=0)
    return pool_semantic_map(labels, SEGMENTATION_DIM).cpu().numpy()


def save_features(path, features):
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.save(stream, features, allow_pickle=False)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--image-dir", type=Path, help="Defaults to DATA_DIR/images")
    parser.add_argument("--segmentation-dir", type=Path, help="Defaults to DATA_DIR/difnet_segmentation")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--weights", type=Path, help="Local pretrained Torchvision checkpoint")
    args = parser.parse_args()
    images = args.image_dir or args.data_dir / "images"
    output = args.segmentation_dir or args.data_dir / "difnet_segmentation"
    if not images.is_dir():
        parser.error(f"Image directory does not exist: {images}")
    paths = sorted(path for path in images.iterdir() if path.is_file()
                   and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"})
    if not paths:
        parser.error(f"No supported images found in {images}")
    if len({path.stem for path in paths}) != len(paths):
        parser.error(f"Found multiple image files with the same stem in {images}")
    pending = [path for path in paths if not (output / f"{path.stem}.npy").is_file()]
    if not pending:
        print(f"All {len(paths):,} segmentation grids already exist in {output}")
        return

    cuda_available = torch.cuda.is_available()
    device = torch.device(("cuda" if cuda_available else "cpu")
                          if args.device == "auto" else args.device)
    if device.type == "cuda" and not cuda_available:
        parser.error("CUDA was requested, but PyTorch cannot access a CUDA GPU")
    weights = DeepLabV3_ResNet101_Weights.DEFAULT
    if args.weights:
        model = deeplabv3_resnet101(weights=None, weights_backbone=None,
                                    num_classes=SEGMENTATION_DIM, aux_loss=True)
        model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    else:
        model = deeplabv3_resnet101(weights=weights)
    model.aux_classifier = None
    model.to(device).eval()
    preset = weights.transforms()
    # Cap the long edge for panoramic inputs while keeping the full frame aligned.
    preprocess = transforms.Compose([
        transforms.Resize(preset.resize_size[0], interpolation=preset.interpolation, max_size=1024),
        transforms.ToTensor(),
        transforms.Normalize(preset.mean, preset.std),
    ])
    output.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {len(pending):,} semantic grids on {device} into {output}", flush=True)
    for index, path in enumerate(pending, start=1):
        save_features(output / f"{path.stem}.npy", extract(model, preprocess, path, device))
        if index % 100 == 0 or index == len(pending):
            print(f"Extracted {index:,}/{len(pending):,} semantic grids", flush=True)


if __name__ == "__main__":
    main()
