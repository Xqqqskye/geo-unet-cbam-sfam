"""Predict indexed segmentation masks from an image directory."""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from utils.utils import resize_image
from workflow import checkpoint_model, device_for, image_paths, image_tensor, input_size


@torch.inference_mode()
def predict_image(model, image, size, device):
    padded, width, height = resize_image(image.convert("RGB"), size)
    logits = model(image_tensor(padded).unsqueeze(0).to(device))
    left, top = (size[0] - width) // 2, (size[1] - height) // 2
    logits = logits[:, :, top:top + height, left:left + width]
    logits = F.interpolate(logits, size=image.size[::-1], mode="bilinear", align_corners=False)
    mask = logits.argmax(dim=1)[0].cpu().numpy()
    return Image.fromarray(mask.astype("uint8" if logits.shape[1] <= 256 else "uint16"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, help="Override checkpoint input size (legacy default: 512)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--prefix", default="")
    args = parser.parse_args()
    if args.images.resolve() == args.output.resolve():
        parser.error("Output must differ from the image directory")
    if "/" in args.prefix or "\\" in args.prefix or ":" in args.prefix:
        parser.error("Prefix must be part of a filename")
    images = image_paths(args.images)
    if not images:
        parser.error("No supported input images found")
    device = device_for(args.device)
    model, saved_size = checkpoint_model(args.checkpoint, device)
    size = input_size(args.size if args.size is not None else saved_size or 512)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, path in images.items():
        with Image.open(path) as image:
            mask = predict_image(model, image, size, device)
        mask.save(args.output / f"{args.prefix}{name}.png")


if __name__ == "__main__":
    main()
