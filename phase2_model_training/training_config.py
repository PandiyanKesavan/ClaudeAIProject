"""
Shared paths and hyperparameters for Phase 2 model training (arcgis.learn).

Detection and segmentation share the same unified taxonomy from Phase 1
(see ../phase1_dataset_prep/taxonomy_config.py). This file only holds the
training-specific settings: where Phase 1's output lives, where trained
models/logs get written, and the per-model hyperparameters.
"""
from pathlib import Path

PHASE2_BASE = Path(__file__).resolve().parent

# Phase 1's unified_data/ output. Override per-run with --data-dir.
DEFAULT_DATA_DIR = PHASE2_BASE.parent / "phase1_dataset_prep" / "unified_data"

MODELS_DIR = PHASE2_BASE / "models"
LOGS_DIR = PHASE2_BASE / "logs"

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
    # Phase 1's unified_data/segmentation/labels/ are single-channel PNGs
    # where each pixel value is a class index (0=background, 1=longitudinal_crack, ...).
    # That is arcgis.learn's "Classified_Tiles" format for pixel classification
    # (UnetClassifier/PSPNetClassifier/DeepLab) -- NOT "RCNN_Masks", which expects
    # one binary mask per object instance for Mask R-CNN. The folder must be
    # named "labels" (not "masks") because prepare_data hardcodes that name.
    # See Phase 2 README.
    "dataset_type": "Classified_Tiles",
    "batch_size": 8,
    "chip_size": 500,
    "backbone": "resnet34",
    "epochs": 40,
    "model_name": "unet_crack_segmenter",
}
