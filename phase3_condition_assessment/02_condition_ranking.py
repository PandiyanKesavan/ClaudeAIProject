"""
Phase 3, Step 2 -- combine detection + segmentation predictions (from
01_run_inference.py, or any predictions in the same format) into a
per-image distress-type summary and condition score/ranking.

Pure Python -- no arcgis dependency, runs anywhere.

Reads, from --predictions-dir (default: ./predictions):
    detections.json            -- optional
    segmentation_masks/*.png   -- optional (at least one of the two must exist)

Writes, to --out-dir (default: ./reports):
    distress_report.json  -- full per-image detail
    distress_report.csv   -- one row per image: score, category, distress types present

Usage:
    python 02_condition_ranking.py [--predictions-dir PATH] [--out-dir PATH]
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from severity_config import (  # noqa: E402
    SEVERITY_WEIGHTS,
    DEDUCTION_CAP_MULTIPLIER,
    COUNT_FACTOR,
    AREA_FACTOR,
    condition_category,
)

DEFAULT_PREDICTIONS_DIR = Path(__file__).resolve().parent / "predictions"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "reports"


def load_detections(predictions_dir: Path):
    det_path = predictions_dir / "detections.json"
    if not det_path.exists():
        return {}
    with open(det_path) as f:
        return json.load(f)


def detection_class_stats(image_record):
    """Returns {class: {"count": int, "area_fraction": float}} for one image's detections."""
    width, height = image_record["width"], image_record["height"]
    image_area = max(width * height, 1)
    stats = defaultdict(lambda: {"count": 0, "area_fraction": 0.0})
    for det in image_record["detections"]:
        cls = det["class"]
        xmin, ymin, xmax, ymax = det["bbox"]
        area = max(xmax - xmin, 0) * max(ymax - ymin, 0)
        stats[cls]["count"] += 1
        stats[cls]["area_fraction"] += area / image_area
    for cls in stats:
        stats[cls]["area_fraction"] = min(stats[cls]["area_fraction"], 1.0)
    return dict(stats)


def segmentation_class_stats(mask_path: Path, class_names):
    mask = np.array(Image.open(mask_path))
    total_pixels = max(mask.size, 1)
    values, counts = np.unique(mask, return_counts=True)
    stats = {}
    for value, count in zip(values, counts):
        if value == 0 or value >= len(class_names):
            continue
        stats[class_names[value]] = {"area_fraction": count / total_pixels}
    return stats


def score_image(detection_stats: dict, segmentation_stats: dict):
    """Combine detection + segmentation stats for one image into a
    condition score (0-100) and per-class deduction breakdown."""
    classes_present = set(detection_stats) | set(segmentation_stats)
    per_class = {}
    total_deduction = 0.0

    for cls in classes_present:
        weight = SEVERITY_WEIGHTS.get(cls, 0)
        count = detection_stats.get(cls, {}).get("count", 0)
        det_area = detection_stats.get(cls, {}).get("area_fraction", 0.0)
        seg_area = segmentation_stats.get(cls, {}).get("area_fraction", 0.0)
        area_fraction = max(det_area, seg_area)

        raw_deduction = weight * (COUNT_FACTOR * count + AREA_FACTOR * area_fraction)
        capped_deduction = min(raw_deduction, weight * DEDUCTION_CAP_MULTIPLIER)

        per_class[cls] = {
            "instance_count": count,
            "area_fraction": round(area_fraction, 4),
            "deduction": round(capped_deduction, 2),
        }
        total_deduction += capped_deduction

    total_deduction = min(total_deduction, 100.0)
    score = round(100.0 - total_deduction, 2)
    return score, condition_category(score), per_class


def main(predictions_dir: Path, out_dir: Path, class_names):
    detections = load_detections(predictions_dir)
    masks_dir = predictions_dir / "segmentation_masks"
    mask_files = sorted(masks_dir.glob("*.png")) if masks_dir.exists() else []

    if not detections and not mask_files:
        print(
            f"No predictions found under {predictions_dir} "
            "(expected detections.json and/or segmentation_masks/*.png). "
            "Run 01_run_inference.py, or "
            "tools/generate_synthetic_predictions.py to test this step."
        )
        return

    # Normalize both sources to filename stem -- detections.json is keyed by
    # the full image filename (e.g. "clean_00.jpg"), mask files are matched
    # by Path.stem (e.g. "clean_00"); mixing the two as-is would treat one
    # image as two separate report entries.
    detections_by_stem = {Path(name).stem: record for name, record in detections.items()}
    mask_by_stem = {p.stem: p for p in mask_files}
    image_ids = sorted(set(detections_by_stem) | set(mask_by_stem))

    report = {}
    for stem in image_ids:
        det_record = detections_by_stem.get(stem)
        detection_stats = detection_class_stats(det_record) if det_record else {}

        mask_path = mask_by_stem.get(stem)
        segmentation_stats = segmentation_class_stats(mask_path, class_names) if mask_path else {}

        score, category, per_class = score_image(detection_stats, segmentation_stats)
        distress_types_present = sorted(per_class)

        report[stem] = {
            "condition_score": score,
            "condition_category": category,
            "distress_types_present": distress_types_present,
            "per_class": per_class,
        }
        print(f"{stem:40s} score={score:6.2f}  {category:12s}  distress={distress_types_present}")

    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "distress_report.json"
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    csv_path = out_dir / "distress_report.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "condition_score", "condition_category", "distress_types_present"])
        for image_id, row in report.items():
            writer.writerow(
                [image_id, row["condition_score"], row["condition_category"], "|".join(row["distress_types_present"])]
            )

    print(f"\nwrote {len(report)} image reports -> {json_path}")
    print(f"wrote summary CSV -> {csv_path}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "phase1_dataset_prep"))
    from taxonomy_config import UNIFIED_CLASSES  # noqa: E402

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-dir", type=Path, default=DEFAULT_PREDICTIONS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    main(args.predictions_dir, args.out_dir, UNIFIED_CLASSES)
