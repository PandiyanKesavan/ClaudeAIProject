"""
Phase 1, Step 5 -- write the final class_map.json and, when running inside
ArcGIS Pro's Python environment (or a clone with the `arcgis` package
installed), build the arcgis.learn databunches for detection and
segmentation training.

Usage:
    python 05_prepare_arcgis_data.py [--base BASE]

Outside ArcGIS Pro this script still runs, it just skips the
arcgis.learn.prepare_data calls and tells you to switch environments.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from taxonomy_config import UNIFIED_CLASSES

try:
    from arcgis.learn import prepare_data

    ARCGIS_AVAILABLE = True
except ImportError:
    ARCGIS_AVAILABLE = False


def main(base: Path):
    det_dir = base / "unified_data/detection"
    seg_dir = base / "unified_data/segmentation"

    class_map_path = base / "unified_data" / "class_map.json"
    with open(class_map_path, "w") as f:
        json.dump({"classes": UNIFIED_CLASSES}, f, indent=2)
    print(f"wrote unified taxonomy -> {class_map_path}")

    if not ARCGIS_AVAILABLE:
        print(
            "arcgis package not found in this environment. Run this step from "
            "ArcGIS Pro's Python Command Prompt (with your cloned environment "
            "active) to build the training databunches."
        )
        return

    if any((det_dir / "labels").glob("*.xml")):
        det_data = prepare_data(
            det_dir,
            batch_size=8,
            chip_size=500,
            seed=42,
            dataset_type="PASCAL_VOC_rectangles",
        )
        print("detection classes:", det_data.classes)

    if any((seg_dir / "labels").glob("*.png")):
        # unified_data/segmentation/labels/ are single-channel PNGs where each
        # pixel value is a class index -- arcgis.learn's "Classified_Tiles"
        # format for pixel classification (UnetClassifier/PSPNetClassifier/
        # DeepLab), not "RCNN_Masks" (per-instance masks for Mask R-CNN). The
        # folder must be named "labels" (not "masks") -- prepare_data hardcodes
        # that name when looking for the sibling label-raster folder.
        seg_data = prepare_data(
            seg_dir,
            batch_size=8,
            chip_size=500,
            seed=42,
            dataset_type="Classified_Tiles",
        )
        print("segmentation classes:", seg_data.classes)

    print("\nPhase 1 complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Project base directory (default: this script's folder).",
    )
    args = parser.parse_args()
    main(args.base)
