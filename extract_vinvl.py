"""Re-extract ViTextCaps features with Microsoft's VinVL X152-C4 detector."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import time
from types import ModuleType

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F
from torchvision.ops import nms
from torchvision.transforms.functional import to_tensor


def make_detector(source, checkpoint, device):
    sys.path.insert(0, str(source.resolve()))
    # The X152-C4 inference path already uses TorchVision for NMS and ROIAlign.
    sys.modules.setdefault("maskrcnn_benchmark._C", ModuleType("maskrcnn_benchmark._C"))
    if not hasattr(np, "float"):
        np.float = float  # The upstream RPN anchor generator uses the removed alias.
    from maskrcnn_benchmark.config import cfg
    from scene_graph_benchmark.AttrRCNN import AttrRCNN
    from scene_graph_benchmark.config import sg_cfg

    config = cfg.clone()
    config.set_new_allowed(True)
    config.merge_from_other_cfg(sg_cfg)
    config.set_new_allowed(False)
    config.merge_from_file(str(source / "sgg_configs/vgattr/vinvl_x152c4.yaml"))
    config.MODEL.DEVICE = str(device)
    config.MODEL.ROI_HEADS.NMS_FILTER = 1
    config.TEST.IGNORE_BOX_REGRESSION = False
    config.TEST.OUTPUT_FEATURE = True
    model = AttrRCNN(config).eval()
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict({key.removeprefix("module."): value for key, value in weights.items()})
    model.to(device)
    post = model.roi_heads.box.post_processor
    post.filter_method = lambda boxes, classes, features: filter_regions(post, boxes, classes, features)
    return model


def filter_regions(post, proposals, num_classes, features):
    """Apply per-class NMS and keep the highest scoring class for each proposal."""
    boxes = proposals.bbox.reshape(-1, num_classes, 4)
    probs = proposals.get_field("scores").reshape(-1, num_classes)
    threshold = post.score_thresh
    while True:
        eligible = probs[:, 1:] >= threshold if threshold else probs[:, 1:] > 0
        image_rows, classes = eligible.nonzero(as_tuple=True)
        classes = classes + 1
        order = classes.argsort(stable=True)
        image_rows, classes = image_rows[order], classes[order]
        class_counts = classes.unique_consecutive(return_counts=True)[1].tolist()
        selected = []
        start = 0
        for count in class_counts:
            end = start + count
            rows, labels = image_rows[start:end], classes[start:end]
            selected.append(nms(boxes[rows, labels], probs[rows, labels], 0.3) + start)
            start = end

        scores = torch.zeros_like(probs)
        if selected:
            indices = torch.cat(selected)
            rows, labels = image_rows[indices], classes[indices]
            scores[rows, labels] = probs[rows, labels]
        confidence, labels = scores.max(dim=1)
        valid = int((confidence > 0).sum())
        if valid >= post.min_detections_per_img or threshold == 0:
            break
        # Lower scores cannot suppress higher scores. Search deeper for the minimum count.
        threshold = threshold / 2 if threshold > 0.0001 else 0

    count = int((confidence >= post.score_thresh).sum())
    count = min(valid, max(post.min_detections_per_img, count), post.detections_per_img)
    keep = confidence.argsort(descending=True)[:count]
    labels = labels[keep]
    selected = type(proposals)(boxes[keep, labels], proposals.size, mode="xyxy")
    selected.add_field("labels", labels)
    selected.add_field("scores", confidence[keep])
    selected.add_field("box_features", features[keep])
    return selected


def grid_boxes():
    rows, columns = torch.meshgrid(torch.arange(7), torch.arange(7), indexing="ij")
    xy = torch.stack((rows.flatten(), columns.flatten()), dim=-1)
    return torch.cat((xy, xy + 1), dim=-1).float()[None] / 7


@torch.inference_mode()
def extract(model, path, device):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    pixels = to_tensor(image)[[2, 1, 0]].mul_(255)
    pixels.sub_(torch.tensor([103.530, 116.280, 123.675])[:, None, None])
    grids = []

    def save_grid(_module, _inputs, outputs):
        grid = F.adaptive_avg_pool2d(outputs[0], (7, 7))[0]
        grids.append(grid.flatten(1).T.contiguous().cpu())

    with model.backbone.register_forward_hook(save_grid):
        regions = model(pixels.to(device))[0].to("cpu").resize((width, height))
    return {
        "region_features": regions.get_field("box_features"),
        "region_boxes": regions.bbox,
        "grid_features": grids[0],
        "grid_boxes": grid_boxes(),
        "object_list": regions.get_field("labels").tolist(),
        "attr_list": [[index for index in row if index]
                      for row in regions.get_field("attr_labels").tolist()],
        "width": width,
        "height": height,
    }


def save_features(directory, image_id, features):
    temporary = directory / f".{image_id}.pending"
    with temporary.open("wb") as stream:
        np.save(stream, features)
    temporary.replace(directory / f"{image_id}.npy")


def learn_labels(fresh, legacy, object_votes, attribute_votes):
    boxes = np.asarray(fresh["region_boxes"])[:, None]
    old_boxes = np.asarray(legacy["region_boxes"])[None]
    intersection = np.maximum(
        np.minimum(boxes[..., 2:], old_boxes[..., 2:])
        - np.maximum(boxes[..., :2], old_boxes[..., :2]), 0
    ).prod(-1)
    union = ((boxes[..., 2:] - boxes[..., :2]).prod(-1)
             + (old_boxes[..., 2:] - old_boxes[..., :2]).prod(-1) - intersection)
    overlaps = intersection / np.maximum(union, 1e-8)
    nearest = overlaps.argmax(axis=1)
    matches = np.where(overlaps[np.arange(len(boxes)), nearest] >= 0.95)[0]
    if not len(matches):
        return
    similarities = F.cosine_similarity(fresh["region_features"][matches],
                                       legacy["region_features"][nearest[matches]])
    for index in matches[similarities.numpy() >= 0.99]:
        old = nearest[index]
        object_votes[fresh["object_list"][index]][legacy["object_list"][old]] += 1
        attributes = fresh["attr_list"][index]
        old_attributes = legacy["attr_list"][old]
        if len(attributes) == len(old_attributes):
            for label, name in zip(attributes, old_attributes):
                attribute_votes[label][name] += 1


def localize(paths, raw, output, legacy, label_map):
    labels = json.loads(label_map.read_text(encoding="utf-8"))
    objects = {int(index): label for label, index in labels["label_to_idx"].items()}
    attributes = {int(index): label for label, index in labels["attribute_to_idx"].items()}
    object_votes, attribute_votes = defaultdict(Counter), defaultdict(Counter)
    for path in paths:
        if (legacy / path.name).is_file():
            fresh = np.load(path, allow_pickle=True).item()
            original = np.load(legacy / path.name, allow_pickle=True).item()
            learn_labels(fresh, original, object_votes, attribute_votes)
    object_names = {key: votes.most_common(1)[0][0] for key, votes in object_votes.items()}
    attribute_names = {key: votes.most_common(1)[0][0] for key, votes in attribute_votes.items()}

    fallback_objects, fallback_attributes = set(), set()
    for path in paths:
        features = np.load(path, allow_pickle=True).item()
        fallback_objects.update(index for index in features["object_list"] if index not in object_names)
        fallback_attributes.update(index for row in features["attr_list"] for index in row
                                   if index not in attribute_names)
        features["object_list"] = [object_names.get(index, objects[index])
                                   for index in features["object_list"]]
        features["attr_list"] = [[attribute_names.get(index, attributes[index]) for index in row]
                                 for row in features["attr_list"]]
        save_features(output, path.stem, features)
    report = {
        "images": len(paths),
        "vietnamese_object_labels": len(object_names),
        "vietnamese_attribute_labels": len(attribute_names),
        "english_object_labels": sorted(objects[index] for index in fallback_objects),
        "english_attribute_labels": sorted(attributes[index] for index in fallback_attributes),
    }
    (raw / "localization.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Microsoft scene_graph_benchmark")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--label-map", type=Path, required=True)
    parser.add_argument("--images", type=Path, default=Path("images"))
    parser.add_argument("--legacy", type=Path, default=Path("vinvl_vinvl"))
    parser.add_argument("--raw", type=Path, required=True, help="Resumable intermediate feature files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--only", nargs="+", help="Extract specific filenames for verification")
    args = parser.parse_args()
    if len({args.raw.resolve(), args.output.resolve(), args.legacy.resolve()}) != 3:
        parser.error("Choose distinct raw, output, and legacy directories")
    images = ([args.images / filename for filename in args.only] if args.only
              else sorted(args.images.glob("*.jpg")))
    if not images or not all(path.is_file() for path in images):
        parser.error("No matching image files")
    args.raw.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    paths = [args.raw / f"{image.stem}.npy" for image in images]
    pending = [image for image, path in zip(images, paths) if not path.exists()]
    torch.set_num_threads(2)
    if pending:
        device = torch.device(args.device)
        model = make_detector(args.source, args.checkpoint, device)
        start = time.monotonic()
        for index, image in enumerate(pending, start=1):
            save_features(args.raw, image.stem, extract(model, image, device))
            if index == 1 or index % 100 == 0 or index == len(pending):
                print(f"Extracted {index:,}/{len(pending):,} images in "
                      f"{time.monotonic() - start:.1f}s", flush=True)
    localize(paths, args.raw, args.output, args.legacy, args.label_map)


if __name__ == "__main__":
    main()
