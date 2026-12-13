"""Shared data and checkpoint handling for training and prediction."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from nets.unet import Unet
from utils.utils import resize_image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def image_paths(folder, suffixes=IMAGE_SUFFIXES):
    paths = {}
    for path in sorted(Path(folder).iterdir()):
        if path.is_file() and path.suffix.lower() in suffixes:
            if path.stem in paths:
                raise ValueError(f"Duplicate image ID: {path.stem}")
            paths[path.stem] = path
    return paths


def input_size(value):
    if value < 32 or value % 32:
        raise ValueError("Input size must be a positive multiple of 32")
    return value, value


def image_tensor(image):
    return torch.from_numpy(np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255)


def device_for(name):
    return torch.device("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else torch.device(name)


def read_checkpoint(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state = payload.get("model", payload)
    metadata_size = payload.get("input_size") if "model" in payload else None
    return {key.removeprefix("module."): value for key, value in state.items()}, metadata_size


def checkpoint_model(path, device):
    state, size = read_checkpoint(path)
    backbone = "resnet50" if any(key.startswith("resnet.") for key in state) else "vgg"
    model = Unet(num_classes=state["final.weight"].shape[0], backbone=backbone)
    model.load_state_dict(state)
    return model.to(device).eval(), size


def read_ids(path):
    ids = Path(path).read_text(encoding="utf-8").split()
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"Expected nonempty, unique image IDs in {path}")
    return ids


class VocDataset(Dataset):
    def __init__(self, root, split, size, classes, augment=False):
        root = Path(root)
        images = image_paths(root / "JPEGImages")
        masks = image_paths(root / "SegmentationClass", {".png"})
        ids = read_ids(root / "ImageSets" / "Segmentation" / f"{split}.txt")
        self.samples = [(images[name], masks[name]) for name in ids]
        self.size = size
        self.classes = classes
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, mask_path = self.samples[index]
        with Image.open(image_path) as image, Image.open(mask_path) as mask:
            if image.size != mask.size or np.asarray(mask).ndim != 2:
                raise ValueError(f"Expected matching image and indexed mask: {mask_path}")
            if self.augment and torch.rand(()).item() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            padded, width, height = resize_image(image.convert("RGB"), self.size)
            mask = np.asarray(mask.resize((width, height), Image.Resampling.NEAREST))
        valid = (mask >= 0) & (mask < self.classes)
        target = np.full(self.size[::-1], self.classes, dtype=np.int64)
        left, top = (self.size[0] - width) // 2, (self.size[1] - height) // 2
        target[top:top + height, left:left + width] = np.where(valid, mask, self.classes)
        return image_tensor(padded), torch.from_numpy(target)
