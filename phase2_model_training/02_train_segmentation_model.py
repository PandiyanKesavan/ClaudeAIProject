"""
Phase 2, Step 2 -- train a pixel-classification segmenter (UnetClassifier) on
the unified segmentation dataset produced by Phase 1.

Reads from unified_data/segmentation_export/ -- the output of Phase 1's
06_export_segmentation_training_data.py, which runs ArcGIS Pro's own
"Export Training Data For Deep Learning" tool (metadata_format=
"Classified_Tiles"). This is NOT the same folder as Phase 1's
unified_data/segmentation/images+labels/ (our own hand-built PNG pairs) --
prepare_data(dataset_type="Classified_Tiles") needs the real Esri export
(images/labels chips plus esri_accumulated_stats.json and an .emd file),
confirmed necessary after a plain images/+labels/ folder produced an
UnboundLocalError inside arcgis.learn's own source. See the Phase 2 README.

Requires ArcGIS Pro's Python environment, or a clone of it with `arcgis`
installed.

Usage:
    python 02_train_segmentation_model.py [--data-dir PATH] [--epochs N]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from training_config import SEGMENTATION, SEGMENTATION_CLASS_MAPPING, MODELS_DIR, LOGS_DIR, SEED, DEFAULT_DATA_DIR

try:
    from arcgis.learn import UnetClassifier, prepare_data

    ARCGIS_AVAILABLE = True
except ImportError:
    ARCGIS_AVAILABLE = False


def main(data_dir: Path, epochs: int):
    seg_dir = data_dir / "segmentation_export"
    if not seg_dir.exists() or not any(seg_dir.iterdir()):
        print(
            f"segmentation export not found at {seg_dir} -- run Phase 1's "
            "06_export_segmentation_training_data.py first (requires ArcGIS Pro)."
        )
        return

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    if not ARCGIS_AVAILABLE:
        print(
            "arcgis package not found in this environment. Run this step from "
            "ArcGIS Pro's Python Command Prompt (with your cloned environment "
            "active) to actually train the segmenter."
        )
        return

    data = prepare_data(
        seg_dir,
        class_mapping=SEGMENTATION_CLASS_MAPPING,
        batch_size=SEGMENTATION["batch_size"],
        chip_size=SEGMENTATION["chip_size"],
        dataset_type=SEGMENTATION["dataset_type"],
        seed=SEED,
    )
    print("segmentation classes:", data.classes)

    model = UnetClassifier(data, backbone=SEGMENTATION["backbone"])

    suggested_lr = model.lr_find()
    print("suggested lr:", suggested_lr)

    model.fit(epochs=epochs, lr=suggested_lr)

    miou = model.mIOU()
    print("per-class mean IoU:", miou)

    model_dir = MODELS_DIR / SEGMENTATION["model_name"]
    # save()'s directory argument is the full path passed as name_or_path
    # itself -- there is no separate path= kwarg (passing one collides with
    # an internal use of that name and raises
    # "got multiple values for argument 'path'").
    model.save(str(model_dir), publish=False)
    print(f"saved segmentation model -> {model_dir}")

    metrics_path = LOGS_DIR / "segmentation_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump({"epochs": epochs, "mean_iou": miou}, f, indent=2)
    print(f"wrote metrics -> {metrics_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Path to Phase 1's unified_data/ folder (default: ../phase1_dataset_prep/unified_data).",
    )
    parser.add_argument("--epochs", type=int, default=SEGMENTATION["epochs"])
    args = parser.parse_args()
    main(args.data_dir, args.epochs)
