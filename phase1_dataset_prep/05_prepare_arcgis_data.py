"""
Phase 1, Step 5 -- write the final class_map.json and, when running inside
ArcGIS Pro's Python environment (or a clone with the `arcgis` package
installed), build the arcgis.learn databunches for detection and
segmentation training.

The detection databunch check runs straight off unified_data/detection/
(PASCAL VOC). The segmentation databunch check needs
unified_data/segmentation_export/ -- the output of
06_export_segmentation_training_data.py -- NOT the raw
unified_data/segmentation/images/+labels/ PNG pair Step 3 produces. A
hand-built PNG pair is not sufficient for
prepare_data(dataset_type="Classified_Tiles") no matter what the label
folder is named; confirmed live, it raises an UnboundLocalError inside
arcgis.learn's own source either way. If segmentation_export/ doesn't
exist yet, this step just reports that and still succeeds for detection.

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
    # NOT unified_data/segmentation/ -- a hand-built images/+labels/ PNG pair
    # is not sufficient for prepare_data(dataset_type="Classified_Tiles"), no
    # matter what the label folder is named (confirmed live: raises
    # UnboundLocalError inside arcgis.learn's own source either way).
    # segmentation_export/ is 06_export_segmentation_training_data.py's
    # output -- the real ArcGIS "Export Training Data For Deep Learning"
    # export -- and must be built (in ArcGIS Pro) before this check can pass.
    seg_dir = base / "unified_data/segmentation_export"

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

    if seg_dir.exists() and any(seg_dir.iterdir()):
        # Without class_mapping, arcgis.learn reports classes by the raw
        # pixel/RAT value from 06's export (e.g. "NoData", "1") instead of
        # our taxonomy names -- confirmed live. class_mapping overrides that.
        class_mapping = {i: name for i, name in enumerate(UNIFIED_CLASSES)}
        seg_data = prepare_data(
            seg_dir,
            class_mapping=class_mapping,
            batch_size=8,
            chip_size=256,  # must match (or be <=) 06's --tile-size (default 256)
            seed=42,
            dataset_type="Classified_Tiles",
        )
        print("segmentation classes:", seg_data.classes)
    else:
        print(
            f"segmentation export not found at {seg_dir} -- run "
            "06_export_segmentation_training_data.py first (requires ArcGIS "
            "Pro), then re-run this step."
        )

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
