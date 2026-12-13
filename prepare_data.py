"""Convert imagery, prepare paired chips and generate VOC split files."""
import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image

from workflow import image_paths


def convert(source, output, mode):
    if source.resolve() == output.resolve():
        raise ValueError("Choose a separate output directory")
    output.mkdir(parents=True, exist_ok=True)
    for name, path in image_paths(source).items():
        with Image.open(path) as image:
            if mode == "binary":
                values = np.asarray(image)
                if values.ndim != 2 or not np.isin(values, [0, 1, 255]).all():
                    raise ValueError(f"Expected a binary 0/1 or 0/255 mask: {path}")
                Image.fromarray((values != 0).astype(np.uint8)).save(output / f"{name}.png")
            else:
                image.convert("RGB").save(output / f"{name}.{mode}")


def split_voc(root, val_fraction, test_fraction, seed):
    if not 0 < val_fraction < 1 or not 0 <= test_fraction < 1 - val_fraction:
        raise ValueError("Choose positive validation and nonnegative test fractions totaling less than 1")
    images = image_paths(root / "JPEGImages")
    masks = image_paths(root / "SegmentationClass", {".png"})
    if images.keys() != masks.keys():
        raise ValueError("VOC image and mask IDs must match")
    ids = sorted(images)
    random.Random(seed).shuffle(ids)
    val_count = max(1, round(len(ids) * val_fraction))
    test_count = max(1, round(len(ids) * test_fraction)) if test_fraction else 0
    cut = val_count + test_count
    if cut >= len(ids):
        raise ValueError("Too few pairs for the selected splits")
    val, test, train = ids[:val_count], ids[val_count:cut], ids[cut:]
    folder = root / "ImageSets" / "Segmentation"
    folder.mkdir(parents=True, exist_ok=True)
    for name, subset in {"train": train, "val": val, "test": test, "trainval": train + val}.items():
        (folder / f"{name}.txt").write_text("".join(f"{item}\n" for item in sorted(subset)), encoding="utf-8")


def crop_pairs(image_path, mask_path, output, size, count, seed):
    if min(size, count) < 1:
        raise ValueError("Size and count must be positive")
    rng = random.Random(seed)
    with Image.open(image_path) as image, Image.open(mask_path) as mask:
        if image.size != mask.size or min(image.size) < size or np.asarray(mask).ndim != 2:
            raise ValueError("Expected aligned image and indexed mask, at least as large as a chip")
        for index in range(count):
            x, y = (rng.randint(0, side - size) for side in image.size)
            box = x, y, x + size, y + size
            save_pair(output, f"{image_path.stem}_{index:05}", image.crop(box), mask.crop(box))


def save_pair(output, name, image, mask):
    images, masks = output / "JPEGImages", output / "SegmentationClass"
    images.mkdir(parents=True, exist_ok=True)
    masks.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(images / f"{name}.jpg")
    mask.save(masks / f"{name}.png")


def augment_pairs(root, output):
    if root.resolve() == output.resolve():
        raise ValueError("Choose a separate output dataset")
    images = image_paths(root / "JPEGImages")
    masks = image_paths(root / "SegmentationClass", {".png"})
    if images.keys() != masks.keys():
        raise ValueError("VOC image and mask IDs must match")
    transforms = {"h": Image.Transpose.FLIP_LEFT_RIGHT,
                  "v": Image.Transpose.FLIP_TOP_BOTTOM, "hv": Image.Transpose.ROTATE_180}
    for name, path in images.items():
        with Image.open(path) as image, Image.open(masks[name]) as mask:
            if image.size != mask.size or np.asarray(mask).ndim != 2:
                raise ValueError(f"Expected matching image and indexed mask: {name}")
            for suffix, transform in transforms.items():
                save_pair(output, f"{name}_{suffix}", image.transpose(transform), mask.transpose(transform))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    convert_parser = commands.add_parser("convert")
    convert_parser.add_argument("source", type=Path)
    convert_parser.add_argument("output", type=Path)
    convert_parser.add_argument("--mode", choices=["jpg", "png", "binary"], required=True)
    split = commands.add_parser("split")
    split.add_argument("root", type=Path)
    split.add_argument("--val", type=float, default=0.1)
    split.add_argument("--test", type=float, default=0)
    split.add_argument("--seed", type=int, default=0)
    crop = commands.add_parser("random-crop")
    crop.add_argument("image", type=Path)
    crop.add_argument("mask", type=Path)
    crop.add_argument("output", type=Path)
    crop.add_argument("--size", type=int, default=512)
    crop.add_argument("--count", type=int, required=True)
    crop.add_argument("--seed", type=int, default=0)
    augment = commands.add_parser("augment")
    augment.add_argument("root", type=Path)
    augment.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "convert":
        convert(args.source, args.output, args.mode)
    elif args.command == "split":
        split_voc(args.root, args.val, args.test, args.seed)
    elif args.command == "random-crop":
        crop_pairs(args.image, args.mask, args.output, args.size, args.count, args.seed)
    else:
        augment_pairs(args.root, args.output)


if __name__ == "__main__":
    main()
