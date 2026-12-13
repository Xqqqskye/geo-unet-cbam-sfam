"""Train the CBAM/SFAM U-Net on a VOC-style segmentation dataset."""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from nets.unet import Unet
from nets.unet_training import Dice_loss
from workflow import VocDataset, device_for, input_size, read_checkpoint, read_ids


def epoch_loss(model, batches, classes, device, loss_type, optimizer=None, frozen=False):
    training = optimizer is not None
    model.train(training)
    if frozen:
        model.encoder.eval()
    total, count = 0.0, 0
    with torch.set_grad_enabled(training):
        for images, targets in batches:
            images, targets = images.to(device), targets.to(device)
            valid = targets != classes
            if not valid.any():
                continue
            logits = model(images)
            pixel_loss = F.cross_entropy(logits, targets, ignore_index=classes, reduction="none")[valid]
            if loss_type == "focal":
                pixel_loss = 0.5 * (1 - torch.exp(-pixel_loss)).square() * pixel_loss
            # Remove ignored pixels from both Dice operands.
            labels = F.one_hot(targets[valid], classes + 1)[None, None].float()
            valid_logits = logits.movedim(1, -1)[valid].T[None, :, None]
            loss = pixel_loss.mean() + Dice_loss(valid_logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total += loss.item() * len(images)
            count += len(images)
    if not count:
        raise ValueError("No labeled pixels in this split")
    return total / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("voc_root", type=Path, help="Path to VOC2007")
    parser.add_argument("output", type=Path)
    parser.add_argument("--backbone", choices=["vgg", "resnet50"], default="resnet50")
    parser.add_argument("--classes", type=int, default=2)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--freeze-epochs", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--loss", choices=["focal", "ce"], default="focal")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--pretrained", action="store_true")
    weights.add_argument("--weights", type=Path, help="Initialize from a matching segmentation checkpoint")
    args = parser.parse_args()
    if args.batch_size < 1 or args.epochs < 1 or not 2 <= args.classes <= 65536:
        parser.error("Expected a positive batch size and epoch count, and 2–65536 classes")
    if not 0 <= args.freeze_epochs <= args.epochs or args.lr <= 0 or args.workers < 0:
        parser.error("Invalid freeze epochs, learning rate or worker count")
    torch.manual_seed(args.seed)
    size = input_size(args.size)
    device = device_for(args.device)
    splits = args.voc_root / "ImageSets" / "Segmentation"
    if set(read_ids(splits / "train.txt")) & set(read_ids(splits / "val.txt")):
        parser.error("Training and validation splits share image IDs")
    loaders = {}
    for split in ("train", "val"):
        dataset = VocDataset(args.voc_root, split, size, args.classes, augment=split == "train")
        if (split == "train" and args.backbone == "resnet50" and args.size == 32
                and args.freeze_epochs < args.epochs
                and (args.batch_size == 1 or len(dataset) % args.batch_size == 1 or len(dataset) == 1)):
            parser.error("ResNet50 at size 32 requires at least two samples per training batch")
        loaders[split] = DataLoader(dataset, batch_size=args.batch_size, shuffle=split == "train",
                                    num_workers=args.workers, pin_memory=device.type == "cuda")
    model = Unet(num_classes=args.classes, pretrained=args.pretrained, backbone=args.backbone)
    if args.weights:
        model.load_state_dict(read_checkpoint(args.weights)[0])
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr * 0.01)
    args.output.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(args.epochs):
        if epoch < args.freeze_epochs:
            model.freeze_backbone()
        elif epoch == args.freeze_epochs:
            model.unfreeze_backbone()
        train = epoch_loss(model, loaders["train"], args.classes, device, args.loss,
                           optimizer, frozen=epoch < args.freeze_epochs)
        val = epoch_loss(model, loaders["val"], args.classes, device, args.loss)
        scheduler.step()
        print(f"Epoch {epoch + 1}/{args.epochs} train={train:.4f} val={val:.4f}", flush=True)
        payload = {"model": model.state_dict(), "input_size": args.size}
        for name in ("last", "best") if val < best else ("last",):
            path = args.output / f"{name}.pth"
            temp = path.with_suffix(".tmp")
            torch.save(payload, temp)
            temp.replace(path)
        best = min(best, val)


if __name__ == "__main__":
    main()
