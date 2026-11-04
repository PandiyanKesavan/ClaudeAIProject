"""
Phase 1, Step 3 -- convert the Roboflow "Crack Segmentation Dataset" (YOLOv8
segmentation export: normalized polygons in .txt label files) into unified
taxonomy PNG masks under unified_data/segmentation/.

Expects, under <base>/raw_data/roboflow_crack_seg/:
    data.yaml
    train/images/*.jpg (or .png), train/labels/*.txt
    valid/images/..., valid/labels/...
    test/images/...,  test/labels/...

Usage:
    python 03_convert_roboflow_seg.py [--base BASE]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from taxonomy_config import UNIFIED_CLASSES, ROBOFLOW_SEG_LABEL_MAP, unified_index

SPLITS = ["train", "valid", "test"]


def load_class_names(data_yaml_path):
    with open(data_yaml_path) as f:
        data = yaml.safe_load(f)
    names = data["names"]
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names.keys())]
    return names


def polygon_txt_to_mask(label_path, img_shape, class_names, stats):
    h, w = img_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    kept_any = False
    if not label_path.exists():
        return None
    with open(label_path) as f:
        lines = [l.strip() for l in f if l.strip()]
    for line in lines:
        parts = line.split()
        class_id = int(parts[0])
        coords = list(map(float, parts[1:]))
        if class_id >= len(class_names):
            stats["bad_class_id"] += 1
            continue
        raw_label = class_names[class_id]
        result = unified_index(raw_label, ROBOFLOW_SEG_LABEL_MAP)
        if result is None:
            stats["dropped_class"] += 1
            continue
        _, unified_idx = result
        points = np.array(coords, dtype=np.float32).reshape(-1, 2)
        points[:, 0] *= w
        points[:, 1] *= h
        points = points.astype(np.int32)
        cv2.fillPoly(mask, [points], color=unified_idx)
        kept_any = True
    return mask if kept_any else None


def process_seg_split(roboflow_src, split, out_images, out_masks, stats):
    img_dir = roboflow_src / split / "images"
    label_dir = roboflow_src / split / "labels"
    data_yaml = roboflow_src / "data.yaml"
    if not img_dir.exists():
        print(f"skip  {split}: no images folder at {img_dir}")
        return
    class_names = load_class_names(data_yaml)
    print(f"\n{split}: classes in source data.yaml: {class_names}")
    img_files = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))
    print(f"{split}: found {len(img_files)} images")
    for img_path in img_files:
        stats["seen"] += 1
        img = cv2.imread(str(img_path))
        if img is None:
            stats["unreadable_image"] += 1
            continue
        label_path = label_dir / (img_path.stem + ".txt")
        mask = polygon_txt_to_mask(label_path, img.shape, class_names, stats)
        if mask is None:
            stats["dropped_empty"] += 1
            continue
        out_name = f"roboflow_crack_seg__{split}__{img_path.stem}"
        cv2.imwrite(str(out_images / f"{out_name}{img_path.suffix}"), img)
        cv2.imwrite(str(out_masks / f"{out_name}.png"), mask)
        stats["written"] += 1


def main(base: Path):
    out_images = base / "unified_data/segmentation/images"
    # Folder must be named "labels" (not "masks") -- arcgis.learn's
    # prepare_data(dataset_type="Classified_Tiles") hardcodes that name
    # when looking for the sibling label-raster folder next to "images".
    out_masks = base / "unified_data/segmentation/labels"
    out_images.mkdir(parents=True, exist_ok=True)
    out_masks.mkdir(parents=True, exist_ok=True)
    roboflow_src = base / "raw_data" / "roboflow_crack_seg"

    stats = {
        "seen": 0,
        "dropped_empty": 0,
        "dropped_class": 0,
        "bad_class_id": 0,
        "unreadable_image": 0,
        "written": 0,
    }

    if not roboflow_src.exists():
        print(
            f"'{roboflow_src}' not found -- download the Roboflow Crack Segmentation "
            f"Dataset (YOLOv8 segmentation export) and extract it there first."
        )
    else:
        for split in SPLITS:
            process_seg_split(roboflow_src, split, out_images, out_masks, stats)

    print("\n--- Segmentation conversion summary ---")
    for k, v in stats.items():
        print(f"{k:16s}: {v}")
    return stats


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
