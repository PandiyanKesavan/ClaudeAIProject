"""
Phase 1, Step 4 -- stratified train/val/test split (by dominant class per
sample) for both the detection and segmentation unified datasets, plus a
class-balance audit CSV.

Usage:
    python 04_split_and_audit.py [--base BASE]
"""
import argparse
import csv
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from taxonomy_config import UNIFIED_CLASSES

TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.15, 0.15
SEED = 42


def dominant_class_for_detection(xml_path):
    tree = ET.parse(xml_path)
    names = [obj.find("name").text for obj in tree.getroot().findall("object")]
    return Counter(names).most_common(1)[0][0]


def dominant_class_for_mask(mask_path):
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    values, counts = np.unique(mask, return_counts=True)
    fg = [(v, c) for v, c in zip(values, counts) if v != 0]
    if not fg:
        return "background"
    top_index = max(fg, key=lambda vc: vc[1])[0]
    return UNIFIED_CLASSES[top_index]


def stratified_split(stems, labels):
    label_counts = Counter(labels)
    # train_test_split needs >=2 members per stratum for each split it makes.
    can_stratify = min(label_counts.values()) >= 2 and len(stems) >= 3
    stratify_arg = labels if can_stratify else None

    train_stems, temp_stems, train_labels, temp_labels = train_test_split(
        stems, labels, train_size=TRAIN_FRAC, stratify=stratify_arg, random_state=SEED
    )
    val_relative = VAL_FRAC / (VAL_FRAC + TEST_FRAC)
    temp_counts = Counter(temp_labels)
    can_stratify_temp = min(temp_counts.values()) >= 2 and len(temp_stems) >= 2
    stratify_temp_arg = temp_labels if can_stratify_temp else None
    val_stems, test_stems = train_test_split(
        temp_stems, train_size=val_relative, stratify=stratify_temp_arg, random_state=SEED
    )
    return train_stems, val_stems, test_stems


def write_split(out_dir, name, stems):
    with open(out_dir / f"{name}.txt", "w") as f:
        f.write("\n".join(stems))


def audit_rows(dataset_part, labels):
    counts = Counter(labels)
    return [
        {"dataset_part": dataset_part, "class": cls, "instance_count": counts.get(cls, 0)}
        for cls in UNIFIED_CLASSES
    ]


def main(base: Path):
    det_dir = base / "unified_data/detection"
    seg_dir = base / "unified_data/segmentation"
    audit_rows_all = []

    xml_files = sorted((det_dir / "labels").glob("*.xml"))
    if xml_files:
        stems = [p.stem for p in xml_files]
        labels = [dominant_class_for_detection(p) for p in xml_files]
        train_s, val_s, test_s = stratified_split(stems, labels)
        write_split(det_dir, "train", train_s)
        write_split(det_dir, "val", val_s)
        write_split(det_dir, "test", test_s)
        audit_rows_all += audit_rows("detection", labels)
        print(f"detection: {len(train_s)} train / {len(val_s)} val / {len(test_s)} test")
    else:
        print("detection: no XML labels found -- check Step 2 output")

    mask_files = sorted((seg_dir / "labels").glob("*.png"))
    if mask_files:
        stems = [p.stem for p in mask_files]
        labels = [dominant_class_for_mask(p) for p in mask_files]
        train_s, val_s, test_s = stratified_split(stems, labels)
        write_split(seg_dir, "train", train_s)
        write_split(seg_dir, "val", val_s)
        write_split(seg_dir, "test", test_s)
        audit_rows_all += audit_rows("segmentation", labels)
        print(f"segmentation: {len(train_s)} train / {len(val_s)} val / {len(test_s)} test")
    else:
        print("segmentation: no masks found -- check Step 3 output")

    audit_path = base / "unified_data" / "dataset_audit.csv"
    with open(audit_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset_part", "class", "instance_count"])
        writer.writeheader()
        writer.writerows(audit_rows_all)

    print(f"\nClass balance audit written to: {audit_path}")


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
