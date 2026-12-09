"""Merge prediction tiles named pred_image_<column>_<row>.png."""
import argparse
import re
from pathlib import Path

import numpy as np
from PIL import Image


def merge_images(input_folder, output_file, crop_size, overlap, recolor_blue=False):
    from osgeo import gdal
    if crop_size <= 0 or not 0 <= overlap < crop_size:
        raise ValueError("Require crop_size > 0 and 0 <= overlap < crop_size")
    pattern = re.compile(r"^pred_image_(\d+)_(\d+)\.png$")
    tiles = {}
    for path in Path(input_folder).iterdir():
        match = pattern.fullmatch(path.name)
        if match:
            tiles[tuple(map(int, match.groups()))] = path
    if not tiles:
        raise ValueError("No tiles found with the expected naming")
    columns = max(x for x, _ in tiles) + 1
    rows = max(y for _, y in tiles) + 1
    if len(tiles) != columns * rows:
        raise ValueError("Tile grid is incomplete; indices must start at zero")
    step = crop_size - overlap
    width, height = step * columns + overlap, step * rows + overlap
    merged = np.zeros((height, width, 3), dtype=np.uint8)
    for x in range(columns):
        for y in range(rows):
            with Image.open(tiles[x, y]) as image:
                tile = np.asarray(image.convert("RGB"))
            if tile.shape != (crop_size, crop_size, 3):
                raise ValueError(f"Unexpected tile dimensions: {tiles[x, y]}")
            merged[y * step:y * step + crop_size, x * step:x * step + crop_size] = tile
    if recolor_blue:
        merged[merged[:, :, 0] > 0] = [0, 0, 255]
    dataset = gdal.GetDriverByName("GTiff").Create(str(output_file), width, height, 3, gdal.GDT_Byte)
    if dataset is None:
        raise RuntimeError(f"Could not create output: {output_file}")
    for band in range(3):
        dataset.GetRasterBand(band + 1).WriteArray(merged[:, :, band])
    dataset = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_folder")
    parser.add_argument("output_file")
    parser.add_argument("--crop-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--recolor-blue", action="store_true")
    args = parser.parse_args()
    merge_images(args.input_folder, args.output_file, args.crop_size, args.overlap, args.recolor_blue)


if __name__ == "__main__":
    main()
