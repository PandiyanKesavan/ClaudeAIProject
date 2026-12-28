"""
Phase 1, Step 3b -- convert RoadRuttingDatasetSekilab's pixel-level masks
into unified taxonomy PNG masks under unified_data/segmentation/, the same
folder Step 3's Roboflow conversion writes to.

This is the only segmentation-ready source for `rutting` found so far --
RDD2022/Roboflow (Step 3) only ever covered `longitudinal_crack` at the
pixel level, so this is the first real fix for that gap. Several other
candidate multi-class pavement segmentation datasets (Pavementscapes,
PaveSeg-Dataset) turned out to be unusable (dead download link with no
maintainer response in 1+ years; application process for the full dataset
not yet published, respectively) -- see Phase 1's README.

Expects, under <base>/raw_data/RoadRuttingDatasetSekilab/:
    images/*.jpg, images/*.png   (mixed extensions -- confirmed real data has both)
    labels/semantic_segmentation_brush_labels/labels_masks_npy/*.npy

The .npy files are confirmed (via direct inspection of real downloaded
data) to be clean binary arrays: 0 = background, 1 = rutting -- not the
sibling labels_masks_png/ folder, which turned out to be a 3-channel RGB
preview render, not a usable class-index mask. No train/val/test split
subfolders exist in the source -- it ships as one flat pool, same as
Attain; 04_split_and_audit.py does the stratified split afterward.

License: CC BY 4.0 -- confirmed via the dataset's own Mendeley Data page
license popup (same confirmation method used for Attain). Attribution
required. DOI: 10.17632/v8mbnvx8pv.1

Usage:
    python 03b_convert_rutting.py [--base BASE] [--limit N]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from taxonomy_config import CLASS_TO_INDEX  # noqa: E402

RUTTING_INDEX = CLASS_TO_INDEX["rutting"]
IMAGE_EXTENSIONS = (".jpg", ".png")


def find_matching_image(images_dir: Path, stem: str):
    for ext in IMAGE_EXTENSIONS:
        candidate = images_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def copy_image_as_rgb(src_img: Path, out_path: Path):
    """Normalizes to RGB rather than a raw byte-copy -- confirmed live:
    some of this dataset's .png images are RGBA (4-band), which breaks
    ArcGIS's ExportTrainingDataForDeepLearning (ERROR 002860, "Tool
    parameters are inconsistent with the data you are trying to append
    to") partway through a run once mixed in with the RGB-only Roboflow
    images already accumulated in the same output folder."""
    img = Image.open(src_img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    img.save(out_path)


def npy_to_unified_mask(npy_path: Path):
    arr = np.load(npy_path)
    values = set(np.unique(arr).tolist())
    if not values <= {0, 1}:
        return None, values  # unexpected values -- caller decides how to handle
    mask = np.where(arr == 1, RUTTING_INDEX, 0).astype(np.uint8)
    return mask, values


def main(base: Path, limit):
    src_dir = base / "raw_data" / "RoadRuttingDatasetSekilab"
    images_dir = src_dir / "images"
    npy_dir = src_dir / "labels" / "semantic_segmentation_brush_labels" / "labels_masks_npy"
    out_images = base / "unified_data/segmentation/images"
    # Folder must be named "labels" (not "masks") -- arcgis.learn's
    # prepare_data(dataset_type="Classified_Tiles") hardcodes that name.
    out_masks = base / "unified_data/segmentation/labels"

    if not images_dir.exists() or not npy_dir.exists():
        print(f"expected {images_dir} and {npy_dir} -- extract RoadRuttingDatasetSekilab there first.")
        return

    out_images.mkdir(parents=True, exist_ok=True)
    out_masks.mkdir(parents=True, exist_ok=True)

    npy_files = sorted(npy_dir.glob("*.npy"))
    if limit:
        npy_files = npy_files[:limit]
    print(f"rutting (Sekilab): found {len(npy_files)} mask files")

    stats = {"seen": 0, "missing_image": 0, "unexpected_values": 0, "dropped_empty": 0, "written": 0}
    for npy_path in npy_files:
        stats["seen"] += 1
        stem = npy_path.stem
        src_img = find_matching_image(images_dir, stem)
        if src_img is None:
            stats["missing_image"] += 1
            continue

        mask, values = npy_to_unified_mask(npy_path)
        if mask is None:
            stats["unexpected_values"] += 1
            print(f"  skip {stem}: unexpected mask values {sorted(values)} (expected only 0/1)")
            continue
        if not np.any(mask):
            stats["dropped_empty"] += 1
            continue

        out_name = f"rutting_sekilab__{stem}"
        copy_image_as_rgb(src_img, out_images / f"{out_name}{src_img.suffix}")
        cv2.imwrite(str(out_masks / f"{out_name}.png"), mask)
        stats["written"] += 1

    print("\n--- RoadRuttingDatasetSekilab conversion summary ---")
    for k, v in stats.items():
        print(f"{k:16s}: {v}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--base",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Project base directory (default: this script's folder).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N mask files -- use this to test before running the full dataset.",
    )
    args = parser.parse_args()
    main(args.base, args.limit)
