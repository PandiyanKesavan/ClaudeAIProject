"""
Shared paths and hyperparameters for Phase 2 model training (arcgis.learn).

Detection and segmentation share the same unified taxonomy from Phase 1
(see ../phase1_dataset_prep/taxonomy_config.py). This file only holds the
training-specific settings: where Phase 1's output lives, where trained
models/logs get written, and the per-model hyperparameters.
"""
import sys
from pathlib import Path

PHASE2_BASE = Path(__file__).resolve().parent

sys.path.insert(0, str(PHASE2_BASE.parent / "phase1_dataset_prep"))
from taxonomy_config import UNIFIED_CLASSES  # noqa: E402

# Phase 1's unified_data/ output. Override per-run with --data-dir.
DEFAULT_DATA_DIR = PHASE2_BASE.parent / "phase1_dataset_prep" / "unified_data"

MODELS_DIR = PHASE2_BASE / "models"
LOGS_DIR = PHASE2_BASE / "logs"

# Without this, arcgis.learn reports segmentation classes by the raw
# pixel/RAT value from Phase 1's ArcGIS export (e.g. "NoData", "1") instead
# of our taxonomy names -- confirmed live. Pass this as prepare_data's
# class_mapping to override that.
SEGMENTATION_CLASS_MAPPING = {i: name for i, name in enumerate(UNIFIED_CLASSES)}

SEED = 42

DETECTION = {
    # Matches Phase 1's unified_data/detection/ layout (PASCAL VOC bboxes).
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
    # Trained from unified_data/segmentation_export/ -- the output of Phase 1's
    # 06_export_segmentation_training_data.py, which runs ArcGIS Pro's real
    # "Export Training Data For Deep Learning" tool. prepare_data needs that
    # actual export (images/labels chips + esri_accumulated_stats.json + .emd),
    # not a hand-built images/+labels/ PNG pair -- confirmed after the latter
    # raised an UnboundLocalError inside arcgis.learn's own source. See the
    # Phase 2 README.
    "dataset_type": "Classified_Tiles",
    "batch_size": 8,
    # Must match (or be <=) the --tile-size used in
    # 06_export_segmentation_training_data.py (default 256).
    "chip_size": 256,
    "backbone": "resnet34",
    "epochs": 40,
    "model_name": "unet_crack_segmenter",
}
