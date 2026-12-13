"""Merge prediction tiles named pred_image_<column>_<row>.png."""
import argparse
import re
from pathlib import Path

import numpy as np
from PIL import Image


def merge_images(input_folder, output_file, crop_size, overlap, recolor_blue=False, indexed=False,
                 reference=None):
    from osgeo import gdal
    if crop_size <= 0 or not 0 <= overlap < crop_size:
        raise ValueError("Require crop_size > 0 and 0 <= overlap < crop_size")
    if indexed and recolor_blue:
        raise ValueError("Color conversion requires RGB output")
    pattern = re.compile(r"^pred_image_(\d+)_(\d+)\.png$")
    tiles = {}
    for path in Path(input_folder).iterdir():
        match = pattern.fullmatch(path.name)
        if match:
            key = tuple(map(int, match.groups()))
            if key in tiles:
                raise ValueError(f"Duplicate tile coordinates: {key}")
            tiles[key] = path
    if not tiles:
        raise ValueError("No tiles found with the expected naming")
    columns = max(x for x, _ in tiles) + 1
    rows = max(y for _, y in tiles) + 1
    if len(tiles) != columns * rows:
        raise ValueError("Tile grid is incomplete; indices must start at zero")
    step = crop_size - overlap
    width, height = step * columns + overlap, step * rows + overlap
    output_file = Path(output_file)
    if reference is not None and output_file.resolve() == Path(reference).resolve():
        raise ValueError("Output must differ from the reference raster")
    bands = 1 if indexed else 3
    pixel_type = gdal.GDT_UInt16 if indexed else gdal.GDT_Byte
    source = gdal.Open(str(reference)) if reference is not None else None
    if reference is not None and (
        source is None or source.RasterXSize < width or source.RasterYSize < height
    ):
        raise ValueError("Reference raster must cover the stitched grid")
    dataset = gdal.GetDriverByName("GTiff").Create(str(output_file), width, height, bands, pixel_type)
    if dataset is None:
        raise RuntimeError(f"Could not create output: {output_file}")
    if source is not None:
        dataset.SetGeoTransform(source.GetGeoTransform())
        dataset.SetProjection(source.GetProjection())
    for x in range(columns):
        for y in range(rows):
            with Image.open(tiles[x, y]) as image:
                tile = np.array(image if indexed else image.convert("RGB"))
            expected = (crop_size, crop_size) if indexed else (crop_size, crop_size, 3)
            if tile.shape != expected:
                raise ValueError(f"Unexpected tile dimensions: {tiles[x, y]}")
            if indexed and (np.any(tile < 0) or np.any(tile > 65535)):
                raise ValueError(f"Invalid class indices: {tiles[x, y]}")
            if recolor_blue:
                tile[tile[:, :, 0] > 0] = [0, 0, 255]
            for band in range(bands):
                result = dataset.GetRasterBand(band + 1).WriteArray(
                    tile if indexed else tile[:, :, band], x * step, y * step
                )
                if result not in (0, None):
                    raise RuntimeError(f"Could not write tile: {tiles[x, y]}")
    dataset = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_folder")
    parser.add_argument("output_file")
    parser.add_argument("--crop-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--recolor-blue", action="store_true")
    parser.add_argument("--indexed", action="store_true", help="Preserve class indices in a single-band TIFF")
    parser.add_argument("--reference", type=Path, help="Original source raster for georeferencing")
    args = parser.parse_args()
    merge_images(args.input_folder, args.output_file, args.crop_size, args.overlap,
                 args.recolor_blue, args.indexed, args.reference)


if __name__ == "__main__":
    main()
