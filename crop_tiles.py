"""Crop the first band of a raster into numbered, overlapping PNG tiles."""
import argparse
from pathlib import Path

from PIL import Image


def crop_tiles(input_file, output_folder, crop_size=512, overlap=64):
    from osgeo import gdal

    if crop_size <= 0 or not 0 <= overlap < crop_size:
        raise ValueError("Require crop_size > 0 and 0 <= overlap < crop_size")
    dataset = gdal.Open(str(input_file), gdal.GA_ReadOnly)
    if dataset is None:
        raise ValueError(f"Cannot open raster: {input_file}")
    width, height = dataset.RasterXSize, dataset.RasterYSize
    if width < crop_size or height < crop_size:
        raise ValueError("Raster dimensions must be at least crop_size")
    output = Path(output_folder)
    output.mkdir(parents=True, exist_ok=True)
    step = crop_size - overlap
    count = 0
    band = dataset.GetRasterBand(1)
    for x, x_offset in enumerate(range(0, width - crop_size + 1, step)):
        for y, y_offset in enumerate(range(0, height - crop_size + 1, step)):
            data = band.ReadAsArray(x_offset, y_offset, crop_size, crop_size)
            if data is None:
                raise RuntimeError(f"Cannot read raster tile at ({x_offset}, {y_offset})")
            Image.fromarray(data).save(output / f"image_{x}_{y}.png")
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_file")
    parser.add_argument("output_folder")
    parser.add_argument("--crop-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=64)
    args = parser.parse_args()
    count = crop_tiles(args.input_file, args.output_folder, args.crop_size, args.overlap)
    print(f"Saved {count} tiles")


if __name__ == "__main__":
    main()
