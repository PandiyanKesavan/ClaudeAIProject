"""
Generate fake detections.json + segmentation_masks/*.png in the format
01_run_inference.py would produce, so 02_condition_ranking.py can be
exercised end-to-end without a real trained model or ArcGIS Pro. Not for
evaluating model quality -- purely to sanity check the scoring logic.

Writes a handful of images spanning the full condition spectrum:
    clean_*       -- no distress at all -> should score 100 / "Good"
    light_*       -- one or two low-severity instances -> "Good"/"Satisfactory"
    moderate_*    -- several mid-severity instances -> "Fair"/"Poor"
    severe_*      -- heavy pothole/alligator-crack coverage -> "Very Poor"/"Failed"

Usage:
    python tools/generate_synthetic_predictions.py [--out-dir PATH]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "phase1_dataset_prep"))
from taxonomy_config import CLASS_TO_INDEX  # noqa: E402

IMG_SIZE = 200

SCENARIOS = {
    "clean": {"detections": [], "seg_classes": []},
    "light": {
        "detections": [("longitudinal_crack", 0.9, (10, 10, 30, 60))],
        "seg_classes": [],
    },
    "moderate": {
        "detections": [
            ("transverse_crack", 0.85, (20, 20, 80, 40)),
            ("block_crack", 0.7, (100, 100, 150, 150)),
        ],
        "seg_classes": ["longitudinal_crack"],
    },
    "severe": {
        "detections": [
            ("pothole", 0.95, (20, 20, 90, 90)),
            ("pothole", 0.88, (110, 110, 170, 170)),
            ("alligator_crack", 0.8, (0, 120, 60, 200)),
        ],
        "seg_classes": ["alligator_crack", "pothole"],
    },
}


def make_mask(seg_classes):
    mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    if not seg_classes:
        return mask
    band_height = IMG_SIZE // len(seg_classes)
    for i, cls in enumerate(seg_classes):
        y0, y1 = i * band_height, (i + 1) * band_height
        mask[y0:y1, :] = CLASS_TO_INDEX[cls]
    return mask


def main(out_dir: Path):
    detections_out = {}
    masks_dir = out_dir / "segmentation_masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    n_per_scenario = 2
    for scenario_name, spec in SCENARIOS.items():
        for i in range(n_per_scenario):
            image_name = f"{scenario_name}_{i:02d}.jpg"
            stem = Path(image_name).stem

            detections_out[image_name] = {
                "width": IMG_SIZE,
                "height": IMG_SIZE,
                "detections": [
                    {"class": cls, "score": score, "bbox": list(bbox)}
                    for cls, score, bbox in spec["detections"]
                ],
            }

            mask = make_mask(spec["seg_classes"])
            Image.fromarray(mask).save(masks_dir / f"{stem}.png")

    with open(out_dir / "detections.json", "w") as f:
        json.dump(detections_out, f, indent=2)

    total_images = len(SCENARIOS) * n_per_scenario
    print(f"wrote {total_images} synthetic prediction sets -> {out_dir}")
    print(f"  detections.json + segmentation_masks/ for scenarios: {list(SCENARIOS)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "predictions",
    )
    args = parser.parse_args()
    main(args.out_dir)
