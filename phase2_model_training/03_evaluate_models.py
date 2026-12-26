"""
Phase 2, Step 3 -- load the saved detection and segmentation models and
report evaluation metrics (average precision per class, mean IoU per class)
on the Phase 1 test split, in one consolidated report.

Requires ArcGIS Pro's Python environment, or a clone of it with `arcgis`
installed, and models already trained by 01_train_detection_model.py /
02_train_segmentation_model.py.

Usage:
    python 03_evaluate_models.py [--data-dir PATH]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from training_config import DETECTION, SEGMENTATION, SEGMENTATION_CLASS_MAPPING, MODELS_DIR, LOGS_DIR, SEED, DEFAULT_DATA_DIR

try:
    from arcgis.learn import SingleShotDetector, UnetClassifier, prepare_data

    ARCGIS_AVAILABLE = True
except ImportError:
    ARCGIS_AVAILABLE = False


def evaluate_detection(data_dir: Path, report: dict):
    det_dir = data_dir / "detection"
    model_dir = MODELS_DIR / DETECTION["model_name"]
    emd_path = model_dir / f"{DETECTION['model_name']}.emd"
    if not emd_path.exists():
        print(f"skip detection: no trained model at {emd_path} -- run 01_train_detection_model.py first.")
        return
    if not any((det_dir / "labels").glob("*.xml")):
        print(f"skip detection: no dataset at {det_dir}")
        return

    data = prepare_data(
        det_dir,
        batch_size=DETECTION["batch_size"],
        chip_size=DETECTION["chip_size"],
        dataset_type=DETECTION["dataset_type"],
        seed=SEED,
    )
    model = SingleShotDetector.from_model(emd_path=emd_path, data=data)
    ap = model.average_precision_score(detect_thresh=0.5, iou_thresh=0.5)
    print("detection average precision:", ap)
    report["detection"] = {"average_precision": ap}


def evaluate_segmentation(data_dir: Path, report: dict):
    # unified_data/segmentation_export/ is Phase 1's
    # 06_export_segmentation_training_data.py output (the real ArcGIS
    # export), not the raw unified_data/segmentation/ images+labels pair.
    seg_dir = data_dir / "segmentation_export"
    model_dir = MODELS_DIR / SEGMENTATION["model_name"]
    emd_path = model_dir / f"{SEGMENTATION['model_name']}.emd"
    if not emd_path.exists():
        print(f"skip segmentation: no trained model at {emd_path} -- run 02_train_segmentation_model.py first.")
        return
    if not seg_dir.exists() or not any(seg_dir.iterdir()):
        print(f"skip segmentation: no dataset at {seg_dir}")
        return

    data = prepare_data(
        seg_dir,
        class_mapping=SEGMENTATION_CLASS_MAPPING,
        batch_size=SEGMENTATION["batch_size"],
        chip_size=SEGMENTATION["chip_size"],
        dataset_type=SEGMENTATION["dataset_type"],
        seed=SEED,
    )
    model = UnetClassifier.from_model(emd_path=emd_path, data=data)
    miou = model.mIOU()
    print("segmentation mean IoU:", miou)
    report["segmentation"] = {"mean_iou": miou}


def main(data_dir: Path):
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    if not ARCGIS_AVAILABLE:
        print(
            "arcgis package not found in this environment. Run this step from "
            "ArcGIS Pro's Python Command Prompt (with your cloned environment "
            "active) to evaluate the trained models."
        )
        return

    report = {}
    evaluate_detection(data_dir, report)
    evaluate_segmentation(data_dir, report)

    report_path = LOGS_DIR / "evaluation_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nwrote consolidated evaluation report -> {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Path to Phase 1's unified_data/ folder (default: ../phase1_dataset_prep/unified_data).",
    )
    args = parser.parse_args()
    main(args.data_dir)
