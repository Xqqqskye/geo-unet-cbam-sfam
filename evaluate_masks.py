"""Evaluate paired single-channel PNG class-index masks."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def confusion_matrix(ground_truth_dir, prediction_dir, num_classes):
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")
    ground_truth = sorted(Path(ground_truth_dir).glob("*.png"))
    if not ground_truth:
        raise ValueError("No PNG ground-truth masks found")
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for path in ground_truth:
        pred_path = Path(prediction_dir) / path.name
        with Image.open(path) as image:
            truth = np.asarray(image)
        with Image.open(pred_path) as image:
            prediction = np.asarray(image)
        if truth.ndim != 2 or prediction.ndim != 2 or truth.shape != prediction.shape:
            raise ValueError(f"Masks must be single-channel and the same size: {path.name}")
        valid = (truth >= 0) & (truth < num_classes)
        if np.any((prediction[valid] < 0) | (prediction[valid] >= num_classes)):
            raise ValueError(f"Prediction contains out-of-range class indices: {path.name}")
        codes = truth[valid].astype(np.int64) * num_classes + prediction[valid].astype(np.int64)
        matrix += np.bincount(codes, minlength=num_classes ** 2).reshape(num_classes, num_classes)
    return matrix


def metrics(matrix):
    tp = np.diag(matrix).astype(float)
    actual = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    def divide(numerator, denominator):
        return np.divide(numerator, denominator, out=np.full_like(tp, np.nan), where=denominator != 0)
    return {"iou": divide(tp, actual + predicted - tp),
            "f1": divide(2 * tp, actual + predicted),
            "recall": divide(tp, actual),
            "precision": divide(tp, predicted)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ground_truth_dir")
    parser.add_argument("prediction_dir")
    parser.add_argument("--num-classes", type=int, required=True)
    args = parser.parse_args()
    matrix = confusion_matrix(args.ground_truth_dir, args.prediction_dir, args.num_classes)
    print("Confusion matrix (rows: truth, columns: predictions):")
    print(matrix)
    for name, values in metrics(matrix).items():
        print(f"{name}: {values}")


if __name__ == "__main__":
    main()
