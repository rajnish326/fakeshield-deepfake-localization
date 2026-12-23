from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from .metrics import (
    binary_mask,
    compute_iou,
    compute_pixel_f1,
    compute_precision_recall,
)


def load_mask(path: Path, threshold: int) -> np.ndarray:
    image = Image.open(path).convert("L")
    array = np.asarray(image)

    return binary_mask(array, threshold)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate FakeShield localization masks."
    )

    parser.add_argument(
        "--gt",
        required=True,
        help="Directory containing ground-truth masks.",
    )

    parser.add_argument(
        "--pred",
        required=True,
        help="Directory containing predicted masks.",
    )

    parser.add_argument(
        "--output",
        default="localization_results.csv",
        help="CSV output path.",
    )

    parser.add_argument(
        "--threshold",
        type=int,
        default=128,
        help="Prediction mask threshold.",
    )

    args = parser.parse_args()

    gt_dir = Path(args.gt)
    pred_dir = Path(args.pred)
    output_path = Path(args.output)

    gt_files = sorted(
        p for p in gt_dir.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    )

    if not gt_files:
        raise RuntimeError(f"No ground-truth masks found in {gt_dir}")

    results = []

    for gt_path in gt_files:
        pred_path = pred_dir / gt_path.name

        if not pred_path.exists():
            print(f"[WARN] Missing prediction: {gt_path.name}")
            continue

        gt = load_mask(gt_path, 128)
        pred = load_mask(pred_path, args.threshold)

        if gt.shape != pred.shape:
            raise ValueError(
                f"Shape mismatch for {gt_path.name}: "
                f"GT={gt.shape}, prediction={pred.shape}"
            )

        iou = compute_iou(gt, pred)
        f1 = compute_pixel_f1(gt, pred)
        precision, recall = compute_precision_recall(gt, pred)

        results.append(
            {
                "image": gt_path.name,
                "iou": iou,
                "pixel_f1": f1,
                "precision": precision,
                "recall": recall,
            }
        )

    if not results:
        raise RuntimeError("No matching GT/prediction pairs found.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image",
                "iou",
                "pixel_f1",
                "precision",
                "recall",
            ],
        )

        writer.writeheader()
        writer.writerows(results)

    ious = np.array([r["iou"] for r in results])
    f1s = np.array([r["pixel_f1"] for r in results])

    print()
    print("======================================")
    print("FakeShield Localization Evaluation")
    print("======================================")
    print(f"Images evaluated : {len(results)}")
    print(f"Mean IoU         : {ious.mean():.4f}")
    print(f"Median IoU       : {np.median(ious):.4f}")
    print(f"Mean Pixel F1    : {f1s.mean():.4f}")
    print(f"Median Pixel F1  : {np.median(f1s):.4f}")
    print(f"Results          : {output_path}")


if __name__ == "__main__":
    main()
