"""
Phase 2, Step 1 -- train a crack/distress object detector (SingleShotDetector)
on the unified detection dataset produced by Phase 1.

Requires ArcGIS Pro's Python environment, or a clone of it with `arcgis`
installed (see phase1_dataset_prep/run_phase1_notebook.py's docstring for
the one-time clone/environment setup -- the same clone works for training).

Usage:
    python 01_train_detection_model.py [--data-dir PATH] [--epochs N]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from training_config import DETECTION, MODELS_DIR, LOGS_DIR, SEED, DEFAULT_DATA_DIR

try:
    from arcgis.learn import SingleShotDetector, prepare_data

    ARCGIS_AVAILABLE = True
except ImportError:
    ARCGIS_AVAILABLE = False


def main(data_dir: Path, epochs: int):
    det_dir = data_dir / "detection"
    if not det_dir.exists():
        print(f"detection dataset not found at {det_dir} -- run Phase 1 first.")
        return
    if not any((det_dir / "labels").glob("*.xml")):
        print(f"no labels found under {det_dir / 'labels'} -- run Phase 1's conversion steps first.")
        return

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    if not ARCGIS_AVAILABLE:
        print(
            "arcgis package not found in this environment. Run this step from "
            "ArcGIS Pro's Python Command Prompt (with your cloned environment "
            "active) to actually train the detector."
        )
        return

    data = prepare_data(
        det_dir,
        batch_size=DETECTION["batch_size"],
        chip_size=DETECTION["chip_size"],
        dataset_type=DETECTION["dataset_type"],
        seed=SEED,
    )
    print("detection classes:", data.classes)

    model = SingleShotDetector(
        data,
        backbone=DETECTION["backbone"],
        grids=DETECTION["grids"],
        zooms=DETECTION["zooms"],
        ratios=DETECTION["ratios"],
    )

    suggested_lr = model.lr_find()
    print("suggested lr:", suggested_lr)

    model.fit(epochs=epochs, lr=suggested_lr)

    ap = model.average_precision_score(detect_thresh=0.5, iou_thresh=0.5)
    print("per-class average precision:", ap)

    model_dir = MODELS_DIR / DETECTION["model_name"]
    # save()'s directory argument is the full path passed as name_or_path
    # itself -- there is no separate path= kwarg (passing one collides with
    # an internal use of that name and raises
    # "got multiple values for argument 'path'").
    model.save(str(model_dir), publish=False)
    print(f"saved detection model -> {model_dir}")

    metrics_path = LOGS_DIR / "detection_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump({"epochs": epochs, "average_precision": ap}, f, indent=2)
    print(f"wrote metrics -> {metrics_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Path to Phase 1's unified_data/ folder (default: ../phase1_dataset_prep/unified_data).",
    )
    parser.add_argument("--epochs", type=int, default=DETECTION["epochs"])
    args = parser.parse_args()
    main(args.data_dir, args.epochs)
