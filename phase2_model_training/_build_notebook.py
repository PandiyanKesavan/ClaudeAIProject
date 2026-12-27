"""
One-off generator for Phase2_Model_Training.ipynb. Run this whenever the
notebook content needs to change, instead of hand-editing the .ipynb JSON.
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
# Phase 2 -- Model Training

GeoAI Road Crack Detection project -- trains a crack/distress object
detector (SingleShotDetector) and a pixel-classification segmenter
(UnetClassifier) on the unified dataset produced by Phase 1.

Requires ArcGIS Pro's Python environment, or a clone of it with `arcgis`
installed. Run the cells in order, top to bottom."""
)

code(
    """\
import os
import sys
import json
from pathlib import Path

print("Imports OK")"""
)

md("## Bootstrap -- edit `DATA_DIR` below if Phase 1's output lives elsewhere")

code(
    """\
# EDIT THIS PATH if Phase 1's unified_data/ folder is somewhere else
DATA_DIR = Path(r"../phase1_dataset_prep/unified_data")

MODELS_DIR = Path("models")
LOGS_DIR = Path("logs")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

if str(Path.cwd()) not in sys.path:
    sys.path.insert(0, str(Path.cwd()))

print("DATA_DIR:", DATA_DIR.resolve())
print("MODELS_DIR:", MODELS_DIR.resolve())"""
)

md(
    """\
## Training config

Writes `training_config.py` to disk (so it can be imported like a normal
module even though this is a notebook), then imports it back."""
)

code(
    '''\
%%writefile training_config.py
"""
Shared hyperparameters for Phase 2 model training (arcgis.learn).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path("../phase1_dataset_prep").resolve()))
from taxonomy_config import UNIFIED_CLASSES

SEED = 42

DETECTION = {
    "dataset_type": "PASCAL_VOC_rectangles",
    "batch_size": 8,
    "chip_size": 500,
    "backbone": "resnet34",
    "grids": [4],
    "zooms": [1.0],
    "ratios": [[1.0, 1.0]],
    "epochs": 25,
    "model_name": "ssd_crack_detector",
}

SEGMENTATION = {
    # Trained from unified_data/segmentation_export/ -- Phase 1's
    # 06_export_segmentation_training_data.py output (ArcGIS Pro's real
    # "Export Training Data For Deep Learning" tool), not a hand-built
    # images/+labels/ PNG pair -- prepare_data needs the actual export
    # (chips + esri_accumulated_stats.json + .emd).
    "dataset_type": "Classified_Tiles",
    "batch_size": 8,
    # Must match (or be <=) the --tile-size used in
    # 06_export_segmentation_training_data.py (default 256).
    "chip_size": 256,
    "backbone": "resnet34",
    "epochs": 40,
    "model_name": "unet_crack_segmenter",
}

# Without this, arcgis.learn reports segmentation classes by the raw
# pixel/RAT value from Phase 1's ArcGIS export (e.g. "NoData", "1")
# instead of our taxonomy names -- confirmed live. Pass this as
# prepare_data's class_mapping to override that.
SEGMENTATION_CLASS_MAPPING = {i: name for i, name in enumerate(UNIFIED_CLASSES)}'''
)

code(
    """\
from training_config import DETECTION, SEGMENTATION, SEGMENTATION_CLASS_MAPPING, SEED

print("Detection config:", DETECTION)
print("Segmentation config:", SEGMENTATION)"""
)

md("## Step 1 -- train the detector (SingleShotDetector)")

code(
    """\
try:
    from arcgis.learn import SingleShotDetector, prepare_data
    ARCGIS_AVAILABLE = True
except ImportError:
    ARCGIS_AVAILABLE = False
    print("arcgis package not found in this environment -- switch to ArcGIS Pro's "
          "Python environment (with your cloned env active) to run this cell for real.")

det_dir = DATA_DIR / "detection"
detection_metrics = None

if ARCGIS_AVAILABLE and any((det_dir / "labels").glob("*.xml")):
    det_data = prepare_data(
        det_dir, batch_size=DETECTION["batch_size"], chip_size=DETECTION["chip_size"],
        dataset_type=DETECTION["dataset_type"], seed=SEED,
    )
    print("detection classes:", det_data.classes)

    detector = SingleShotDetector(
        det_data, backbone=DETECTION["backbone"], grids=DETECTION["grids"],
        zooms=DETECTION["zooms"], ratios=DETECTION["ratios"],
    )
    suggested_lr = detector.lr_find()
    print("suggested lr:", suggested_lr)

    detector.fit(epochs=DETECTION["epochs"], lr=suggested_lr)

    detection_metrics = detector.average_precision_score(detect_thresh=0.5, iou_thresh=0.5)
    print("per-class average precision:", detection_metrics)

    # save()'s directory argument is the full path passed as name_or_path
    # itself -- there is no separate path= kwarg.
    detector.save(str(MODELS_DIR / DETECTION["model_name"]), publish=False)
    print(f"saved detection model -> {MODELS_DIR / DETECTION['model_name']}")

    with open(LOGS_DIR / "detection_metrics.json", "w") as f:
        json.dump({"epochs": DETECTION["epochs"], "average_precision": detection_metrics}, f, indent=2)
else:
    print("Skipping detector training: arcgis unavailable or no detection labels found "
          f"under {det_dir / 'labels'} (run Phase 1's conversion steps first).")"""
)

md("## Step 2 -- train the segmenter (UnetClassifier)")

code(
    """\
try:
    from arcgis.learn import UnetClassifier
    ARCGIS_AVAILABLE = True
except ImportError:
    ARCGIS_AVAILABLE = False

seg_dir = DATA_DIR / "segmentation_export"
segmentation_metrics = None

if ARCGIS_AVAILABLE and seg_dir.exists() and any(seg_dir.iterdir()):
    seg_data = prepare_data(
        seg_dir, class_mapping=SEGMENTATION_CLASS_MAPPING,
        batch_size=SEGMENTATION["batch_size"], chip_size=SEGMENTATION["chip_size"],
        dataset_type=SEGMENTATION["dataset_type"], seed=SEED,
    )
    print("segmentation classes:", seg_data.classes)

    segmenter = UnetClassifier(seg_data, backbone=SEGMENTATION["backbone"])
    suggested_lr = segmenter.lr_find()
    print("suggested lr:", suggested_lr)

    segmenter.fit(epochs=SEGMENTATION["epochs"], lr=suggested_lr)

    segmentation_metrics = segmenter.mIOU()
    print("per-class mean IoU:", segmentation_metrics)

    # save()'s directory argument is the full path passed as name_or_path
    # itself -- there is no separate path= kwarg.
    segmenter.save(str(MODELS_DIR / SEGMENTATION["model_name"]), publish=False)
    print(f"saved segmentation model -> {MODELS_DIR / SEGMENTATION['model_name']}")

    with open(LOGS_DIR / "segmentation_metrics.json", "w") as f:
        json.dump({"epochs": SEGMENTATION["epochs"], "mean_iou": segmentation_metrics}, f, indent=2)
else:
    print("Skipping segmenter training: arcgis unavailable or no export found "
          f"at {seg_dir} (run Phase 1's 06_export_segmentation_training_data.py first).")"""
)

md("## Step 3 -- consolidated evaluation report")

code(
    """\
report = {}
if detection_metrics is not None:
    report["detection"] = {"average_precision": detection_metrics}
if segmentation_metrics is not None:
    report["segmentation"] = {"mean_iou": segmentation_metrics}

report_path = LOGS_DIR / "evaluation_report.json"
with open(report_path, "w") as f:
    json.dump(report, f, indent=2)

print(f"wrote consolidated evaluation report -> {report_path}")
print(json.dumps(report, indent=2))"""
)

md(
    """\
## Step 4 -- confirm the Deep Learning Package (.dlpk) exists

No separate packaging step is needed: `model.save()` (Steps 1-2 above)
creates the Esri Model Definition (`.emd`) and the Deep Learning Package
(`.dlpk`) together, as one operation. This cell just checks `MODELS_DIR`
for each model and reports whether its `.dlpk` actually landed, so you
have a definite answer instead of guessing. The `.dlpk` is what you'd
point ArcGIS Pro's native **"Detect Objects Using Deep Learning"** /
**"Classify Pixels Using Deep Learning"** tools at, or use with the Share
tab's Deep Learning option to publish to ArcGIS Online/Enterprise."""
)

code(
    """\
def check_model_dlpk(model_name, models_dir):
    model_dir = models_dir / model_name
    if not model_dir.exists():
        print(f"{model_name:24s} not trained yet -- model_dir does not exist: {model_dir}")
        return
    dlpk_files = sorted(model_dir.glob("*.dlpk"))
    emd_files = sorted(model_dir.glob("*.emd"))
    if dlpk_files:
        for dlpk in dlpk_files:
            size_mb = dlpk.stat().st_size / (1024 * 1024)
            print(f"{model_name:24s} .dlpk found -> {dlpk}  ({size_mb:.1f} MB)")
    elif emd_files:
        print(f"{model_name:24s} trained (.emd present) but NO .dlpk found in {model_dir}. "
              "Check that save_inference_file wasn't set to False, and that your "
              "arcgis Python API version actually packages a .dlpk on save() -- "
              "if not, use ArcGIS Pro's Share tab -> Deep Learning option on the "
              f".emd file ({emd_files[0].name}) to package it manually.")
    else:
        print(f"{model_name:24s} model_dir exists but has no .emd or .dlpk: {model_dir}")

print(f"checking {MODELS_DIR}\\n")
check_model_dlpk(DETECTION["model_name"], MODELS_DIR)
check_model_dlpk(SEGMENTATION["model_name"], MODELS_DIR)
print("\\nPoint ArcGIS Pro's \\"Detect Objects Using Deep Learning\\" (detector) or "
      "\\"Classify Pixels Using Deep Learning\\" (segmenter) tools at a .dlpk to run "
      "native inference, or use the Share tab's Deep Learning option to publish one "
      "to ArcGIS Online/Enterprise.")

print("\\nPhase 2 complete.")"""
)

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.9"},
}

out_path = Path(__file__).resolve().parent / "Phase2_Model_Training.ipynb"
with open(out_path, "w") as f:
    json.dump(nb, f, indent=1)
    f.write("\n")

print(f"wrote {out_path} ({len(cells)} cells)")
