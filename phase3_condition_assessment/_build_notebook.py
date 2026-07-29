"""
One-off generator for Phase3_Condition_Assessment.ipynb. Run this whenever
the notebook content needs to change, instead of hand-editing the .ipynb
JSON.
"""
import json
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))


def code(src):
    cells.append(nbf.v4.new_code_cell(src))


md(
    """\
# Phase 3 -- Condition Ranking & Distress-Type Classification

GeoAI Road Crack Detection project -- runs the Phase 2 trained detector and
segmenter over a folder of images, then turns their raw predictions into a
per-image distress-type summary and a 0-100 condition score/ranking.

Step 1 requires ArcGIS Pro's Python environment. Step 2 (the scoring logic)
is pure Python and runs anywhere -- including against the synthetic
predictions from `tools/generate_synthetic_predictions.py` if you just want
to see how the report looks without a trained model."""
)

code(
    """\
import os
import sys
import json
import csv
from pathlib import Path
from collections import defaultdict

import numpy as np

print("Imports OK")"""
)

md("## Bootstrap")

code(
    """\
PHASE3_BASE = Path.cwd()
PREDICTIONS_DIR = PHASE3_BASE / "predictions"
REPORTS_DIR = PHASE3_BASE / "reports"
PHASE2_MODELS_DIR = PHASE3_BASE.parent / "phase2_model_training" / "models"
PHASE1_TAXONOMY_DIR = PHASE3_BASE.parent / "phase1_dataset_prep"

if str(PHASE1_TAXONOMY_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE1_TAXONOMY_DIR))
if str(PHASE3_BASE) not in sys.path:
    sys.path.insert(0, str(PHASE3_BASE))

from taxonomy_config import UNIFIED_CLASSES, CLASS_TO_INDEX

print("Unified classes:", UNIFIED_CLASSES)
print("Predictions dir:", PREDICTIONS_DIR)"""
)

md(
    """\
## Severity config

Writes `severity_config.py` to disk (so it can be imported like a normal
module), then imports it back. See the module docstring: these weights are
a starting-point heuristic, not a validated pavement-engineering standard."""
)

code(
    '''\
%%writefile severity_config.py
"""
Distress severity weights and condition-score bands. A configurable
heuristic for relative ordering, not a calibrated ASTM D6433 PCI.
"""

SEVERITY_WEIGHTS = {
    "background": 0,
    "longitudinal_crack": 2,
    "transverse_crack": 2,
    "alligator_crack": 5,
    "block_crack": 3,
    "pothole": 8,
    "raveling": 3,
    "rutting": 6,
    "patching": 1,
}

DEDUCTION_CAP_MULTIPLIER = 10
COUNT_FACTOR = 2
AREA_FACTOR = 30

CONDITION_BANDS = [
    (85, 100, "Good"),
    (70, 84, "Satisfactory"),
    (55, 69, "Fair"),
    (40, 54, "Poor"),
    (25, 39, "Very Poor"),
    (0, 24, "Failed"),
]

def condition_category(score: float) -> str:
    for low, high, label in CONDITION_BANDS:
        if low <= score <= high:
            return label
    raise ValueError(f"score {score} out of expected 0-100 range")'''
)

code(
    """\
from severity_config import (
    SEVERITY_WEIGHTS, DEDUCTION_CAP_MULTIPLIER, COUNT_FACTOR, AREA_FACTOR, condition_category,
)

print("Severity weights:", SEVERITY_WEIGHTS)"""
)

md(
    """\
## Step 1 -- run inference (ArcGIS Pro only)

Loads the Phase 2 trained detector + segmenter and runs them over every
image in `IMAGES_DIR`, writing `predictions/detections.json` and
`predictions/segmentation_masks/*.png`. Skips gracefully if `arcgis` or the
trained models aren't available -- use
`tools/generate_synthetic_predictions.py` from a terminal to populate
`predictions/` for testing Step 2 instead."""
)

code(
    """\
# EDIT THIS PATH to the folder of images you want assessed
IMAGES_DIR = Path("../phase1_dataset_prep/unified_data/detection/images")

try:
    from arcgis.learn import SingleShotDetector, UnetClassifier
    from PIL import Image
    ARCGIS_AVAILABLE = True
except ImportError:
    ARCGIS_AVAILABLE = False
    print("arcgis package not found in this environment -- switch to ArcGIS Pro's "
          "Python environment (with your cloned env active) to run this cell for real.")

if ARCGIS_AVAILABLE and IMAGES_DIR.exists():
    from training_config import DETECTION, SEGMENTATION  # phase2_model_training/training_config.py
    image_paths = sorted(p for p in IMAGES_DIR.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    print(f"found {len(image_paths)} images in {IMAGES_DIR}")

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    det_emd = PHASE2_MODELS_DIR / DETECTION["model_name"] / f"{DETECTION['model_name']}.emd"
    seg_emd = PHASE2_MODELS_DIR / SEGMENTATION["model_name"] / f"{SEGMENTATION['model_name']}.emd"

    if det_emd.exists():
        detector = SingleShotDetector.from_model(emd_path=det_emd)
        detections_out = {}
        for img_path in image_paths:
            with Image.open(img_path) as img:
                width, height = img.size
            bboxes, labels, scores = detector.predict(str(img_path), threshold=0.5)
            detections_out[img_path.name] = {
                "width": width, "height": height,
                "detections": [
                    {"class": l, "score": float(s), "bbox": [float(v) for v in b]}
                    for b, l, s in zip(bboxes, labels, scores)
                ],
            }
        with open(PREDICTIONS_DIR / "detections.json", "w") as f:
            json.dump(detections_out, f, indent=2)
        print(f"wrote detections -> {PREDICTIONS_DIR / 'detections.json'}")
    else:
        print(f"skip detection: no trained model at {det_emd}")

    if seg_emd.exists():
        segmenter = UnetClassifier.from_model(emd_path=seg_emd)
        masks_dir = PREDICTIONS_DIR / "segmentation_masks"
        masks_dir.mkdir(parents=True, exist_ok=True)
        for img_path in image_paths:
            predicted = segmenter.predict(str(img_path))
            mask = np.asarray(predicted, dtype=np.uint8)
            Image.fromarray(mask).save(masks_dir / f"{img_path.stem}.png")
        print(f"wrote segmentation masks -> {masks_dir}")
    else:
        print(f"skip segmentation: no trained model at {seg_emd}")
else:
    print("Skipping inference (arcgis unavailable or IMAGES_DIR missing).")"""
)

md("## Step 2 -- condition ranking (pure Python, runs anywhere)")

code(
    """\
def load_detections():
    det_path = PREDICTIONS_DIR / "detections.json"
    if not det_path.exists():
        return {}
    with open(det_path) as f:
        return json.load(f)

def detection_class_stats(image_record):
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

def segmentation_class_stats(mask_path, class_names):
    from PIL import Image as PILImage
    mask = np.array(PILImage.open(mask_path))
    total_pixels = max(mask.size, 1)
    values, counts = np.unique(mask, return_counts=True)
    stats = {}
    for value, count in zip(values, counts):
        if value == 0 or value >= len(class_names):
            continue
        stats[class_names[value]] = {"area_fraction": count / total_pixels}
    return stats

def score_image(detection_stats, segmentation_stats):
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

detections = load_detections()
masks_dir = PREDICTIONS_DIR / "segmentation_masks"
mask_files = sorted(masks_dir.glob("*.png")) if masks_dir.exists() else []

if not detections and not mask_files:
    print(f"No predictions found under {PREDICTIONS_DIR}. Run Step 1, or "
          "tools/generate_synthetic_predictions.py from a terminal, first.")
else:
    detections_by_stem = {Path(name).stem: record for name, record in detections.items()}
    mask_by_stem = {p.stem: p for p in mask_files}
    image_ids = sorted(set(detections_by_stem) | set(mask_by_stem))

    report = {}
    for stem in image_ids:
        det_record = detections_by_stem.get(stem)
        detection_stats = detection_class_stats(det_record) if det_record else {}
        mask_path = mask_by_stem.get(stem)
        segmentation_stats = segmentation_class_stats(mask_path, UNIFIED_CLASSES) if mask_path else {}
        score, category, per_class = score_image(detection_stats, segmentation_stats)
        report[stem] = {
            "condition_score": score,
            "condition_category": category,
            "distress_types_present": sorted(per_class),
            "per_class": per_class,
        }
        print(f"{stem:40s} score={score:6.2f}  {category:12s}  distress={sorted(per_class)}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / "distress_report.json", "w") as f:
        json.dump(report, f, indent=2)
    with open(REPORTS_DIR / "distress_report.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "condition_score", "condition_category", "distress_types_present"])
        for stem, row in report.items():
            writer.writerow([stem, row["condition_score"], row["condition_category"], "|".join(row["distress_types_present"])])

    print(f"\\nwrote {len(report)} image reports -> {REPORTS_DIR / 'distress_report.json'}")
    print("\\nPhase 3 complete.")"""
)

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.9"},
}

out_path = Path(__file__).resolve().parent / "Phase3_Condition_Assessment.ipynb"
with open(out_path, "w") as f:
    json.dump(nb, f, indent=1)
    f.write("\n")

print(f"wrote {out_path} ({len(cells)} cells)")
