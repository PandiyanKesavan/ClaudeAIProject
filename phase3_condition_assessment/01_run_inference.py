"""
Phase 3, Step 1 -- run the Phase 2 trained detector and segmenter over a
folder of road images and write their raw predictions to disk, in the
format 02_condition_ranking.py expects:

    predictions/
        detections.json            -- {image_name: {width, height, detections: [...]}}
        segmentation_masks/*.png   -- one class-index PNG per image (same stem)

Requires ArcGIS Pro's Python environment (or a clone with `arcgis`
installed) and models already trained by phase2_model_training/'s
01_train_detection_model.py / 02_train_segmentation_model.py.

Usage:
    python 01_run_inference.py --images-dir PATH [--out-dir PATH] [--models-dir PATH]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "phase2_model_training"))
from training_config import DETECTION, SEGMENTATION  # noqa: E402

try:
    from arcgis.learn import SingleShotDetector, UnetClassifier
    import numpy as np
    from PIL import Image

    ARCGIS_AVAILABLE = True
except ImportError:
    ARCGIS_AVAILABLE = False

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "phase2_model_training" / "models"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "predictions"


def run_detection(detector, image_paths, threshold=0.5):
    """Returns {image_name: {width, height, detections: [{class, score, bbox}, ...]}}."""
    results = {}
    for img_path in image_paths:
        with Image.open(img_path) as img:
            width, height = img.size
        # SingleShotDetector.predict returns (bboxes, labels, scores) for one image.
        bboxes, labels, scores = detector.predict(str(img_path), threshold=threshold)
        detections = [
            {"class": label, "score": float(score), "bbox": [float(v) for v in bbox]}
            for bbox, label, score in zip(bboxes, labels, scores)
        ]
        results[img_path.name] = {"width": width, "height": height, "detections": detections}
    return results


def run_segmentation(segmenter, image_paths, out_masks_dir):
    out_masks_dir.mkdir(parents=True, exist_ok=True)
    for img_path in image_paths:
        # UnetClassifier.predict returns a class-index array the same size as the input.
        predicted = segmenter.predict(str(img_path))
        mask = np.asarray(predicted, dtype=np.uint8)
        Image.fromarray(mask).save(out_masks_dir / f"{img_path.stem}.png")


def main(images_dir: Path, out_dir: Path, models_dir: Path, threshold: float):
    if not images_dir.exists():
        print(f"images folder not found: {images_dir}")
        return

    image_paths = sorted(
        p for p in images_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    if not image_paths:
        print(f"no images found in {images_dir}")
        return
    print(f"found {len(image_paths)} images in {images_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)

    if not ARCGIS_AVAILABLE:
        print(
            "arcgis package not found in this environment. Run this step from "
            "ArcGIS Pro's Python Command Prompt (with your cloned environment "
            "active) to actually run inference. Use "
            "tools/generate_synthetic_predictions.py to exercise "
            "02_condition_ranking.py without a real model."
        )
        return

    det_emd = models_dir / DETECTION["model_name"] / f"{DETECTION['model_name']}.emd"
    seg_emd = models_dir / SEGMENTATION["model_name"] / f"{SEGMENTATION['model_name']}.emd"

    if det_emd.exists():
        detector = SingleShotDetector.from_model(emd_path=det_emd)
        detections = run_detection(detector, image_paths, threshold=threshold)
        with open(out_dir / "detections.json", "w") as f:
            json.dump(detections, f, indent=2)
        print(f"wrote detections -> {out_dir / 'detections.json'}")
    else:
        print(f"skip detection: no trained model at {det_emd} -- run Phase 2's training first.")

    if seg_emd.exists():
        segmenter = UnetClassifier.from_model(emd_path=seg_emd)
        run_segmentation(segmenter, image_paths, out_dir / "segmentation_masks")
        print(f"wrote segmentation masks -> {out_dir / 'segmentation_masks'}")
    else:
        print(f"skip segmentation: no trained model at {seg_emd} -- run Phase 2's training first.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir", type=Path, required=True, help="Folder of road images to run inference on.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Where to write predictions.")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR, help="Phase 2 models/ folder.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Detection confidence threshold.")
    args = parser.parse_args()
    main(args.images_dir, args.out_dir, args.models_dir, args.threshold)
