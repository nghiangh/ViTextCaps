"""Populate images/ with the ViTextCaps destination IDs."""

import filecmp
import json
import shutil
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import numpy as np
from PIL import Image


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def oriented_size(path):
    with Image.open(path) as image:
        orientation = image.getexif().get(274, 1)
        return image.size[::-1] if orientation in (5, 6, 7, 8) else image.size


def plan_images(root, mapping):
    sources = {path.stem: path for path in (root / "all_images_no_dup").glob("*.jpg")}
    feature_dir = root / "vinvl"
    if not feature_dir.is_dir():
        feature_dir = root / "vinvl_vinvl"
    numeric = defaultdict(set)
    for stem, path in sources.items():
        if stem.isascii() and stem.isdecimal():
            numeric[int(stem)].add(path)

    candidates = defaultdict(set)
    for old_id, new_id in mapping.items():
        if not (new_id.isascii() and new_id.isdecimal()):
            raise ValueError(f"Invalid destination ID {new_id!r}")
        if old_id in sources:
            matches = {sources[old_id]}
        elif old_id.isascii() and old_id.isdecimal():
            matches = numeric[int(old_id)]
        elif old_id.startswith("iimage_") and old_id[1:] in sources:
            matches = {sources[old_id[1:]]}
        else:
            matches = set()
        if not matches:
            raise ValueError(f"No source image for mapping key {old_id!r}")
        candidates[new_id].update(matches)

    selected = {}
    for image_id, paths in candidates.items():
        if len(paths) > 1:
            # The exported VinVL dimensions identify which source was used for this ID.
            features = np.load(feature_dir / f"{image_id}.npy", allow_pickle=True).item()
            size = (features["width"], features["height"])
            paths = {path for path in paths if oriented_size(path) == size}
            if len(paths) != 1:
                raise ValueError(f"No unique source image for destination ID {image_id}")
        selected[image_id] = next(iter(paths))
    return selected


def plan_annotations(root, mapping, image_ids):
    updates = {}
    image_files = {f"{image_id}.jpg" for image_id in image_ids}
    for split in ("train", "dev", "test"):
        path = root / f"vitextcaps_{split}.json"
        rows = read_json(path)
        updated = {}
        changed = 0
        for index, (old_key, row) in enumerate(rows.items()):
            key = str(index)
            if "image_file" in row:
                image_file = row["image_file"]
            else:
                image_id = str(row["image_id"])
                if image_id not in image_ids:
                    image_id = mapping.get(image_id, image_id)
                image_file = f"{image_id}.jpg"
            if image_file not in image_files:
                raise ValueError(f"{path.name} references an unknown image file {image_file!r}")
            if key != old_key or "image_file" not in row or "image_id" in row:
                changed += 1
            updated[key] = {"image_file": image_file}
            updated[key].update((field, value) for field, value in row.items()
                                if field not in ("image_id", "image_file"))
        if changed:
            updates[path] = updated
        print(f"{path.name}: {changed:,} annotation rows to update", flush=True)
    return updates


def main():
    root = Path(__file__).resolve().parent
    mapping = read_json(root / "all_id_mapping.json")
    selected = plan_images(root, mapping)
    annotations = plan_annotations(root, mapping, selected.keys())

    destination = root / "images"
    destination.mkdir(exist_ok=True)
    copies = {}
    for image_id, source in selected.items():
        target = destination / f"{image_id}.jpg"
        if not target.exists() or not filecmp.cmp(source, target, shallow=False):
            copies[target] = source
    replacements = [target for target in copies if target.exists()]
    if replacements or annotations:
        backup = Path(mkdtemp(prefix="vitextcaps-before-rename-"))
        for path in [*replacements, *annotations]:
            shutil.copy2(path, backup / path.name)
        print(f"Backed up {len(replacements) + len(annotations):,} files to {backup}", flush=True)

    with TemporaryDirectory(prefix=".rename-id-", dir=root) as scratch:
        staged = Path(scratch) / "pending"
        for target, source in copies.items():
            shutil.copy2(source, staged)
            staged.replace(target)
        for path, rows in annotations.items():
            staged.write_text(json.dumps(rows, ensure_ascii=False, indent=4) + "\n", encoding="utf-8")
            shutil.copymode(path, staged)
            staged.replace(path)

    print(
        f"{len(selected):,} destination images. "
        f"Copied {len(copies) - len(replacements):,}, replaced {len(replacements):,}, "
        f"kept {len(selected) - len(copies):,} matching files.",
        flush=True,
    )


if __name__ == "__main__":
    main()
