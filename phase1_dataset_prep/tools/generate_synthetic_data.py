"""
Generate small synthetic RDD2022-style and Roboflow-style crack datasets so
the Phase 1 conversion pipeline (scripts 02-04) can be exercised end-to-end
without downloading the real datasets. Not for training -- purely to sanity
check the conversion/split/audit logic.

Usage:
    python tools/generate_synthetic_data.py [--base BASE] [--n-rdd 12] [--n-roboflow 12]
"""
import argparse
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.dom import minidom

import numpy as np
from PIL import Image
import yaml

IMG_SIZE = 64

RDD_CODES = ["D00", "D01", "D10", "D20", "D40", "D43"]  # D43 should get dropped (unmapped)
ROBOFLOW_CLASS_NAMES = ["crack"]


def make_random_image(rng) -> np.ndarray:
    return (rng.integers(0, 255, size=(IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8))


def write_voc_xml(path: Path, filename: str, boxes):
    annotation = ET.Element("annotation")
    ET.SubElement(annotation, "filename").text = filename
    size = ET.SubElement(annotation, "size")
    ET.SubElement(size, "width").text = str(IMG_SIZE)
    ET.SubElement(size, "height").text = str(IMG_SIZE)
    ET.SubElement(size, "depth").text = "3"
    for code, (xmin, ymin, xmax, ymax) in boxes:
        obj = ET.SubElement(annotation, "object")
        ET.SubElement(obj, "name").text = code
        bnd = ET.SubElement(obj, "bndbox")
        ET.SubElement(bnd, "xmin").text = str(xmin)
        ET.SubElement(bnd, "ymin").text = str(ymin)
        ET.SubElement(bnd, "xmax").text = str(xmax)
        ET.SubElement(bnd, "ymax").text = str(ymax)
    xml_str = minidom.parseString(ET.tostring(annotation)).toprettyxml(indent="  ")
    path.write_text(xml_str)


def generate_rdd2022(base: Path, n: int, rng):
    root = base / "raw_data" / "rdd2022"
    img_dir = root / "JPEGImages"
    ann_dir = root / "Annotations"
    img_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    for i in range(n):
        stem = f"synthetic_{i:03d}"
        img = make_random_image(rng)
        Image.fromarray(img).save(img_dir / f"{stem}.jpg")

        code = RDD_CODES[i % len(RDD_CODES)]
        xmin, ymin = int(rng.integers(0, IMG_SIZE // 2)), int(rng.integers(0, IMG_SIZE // 2))
        xmax, ymax = xmin + rng.integers(8, IMG_SIZE // 2), ymin + rng.integers(8, IMG_SIZE // 2)
        write_voc_xml(ann_dir / f"{stem}.xml", f"{stem}.jpg", [(code, (xmin, ymin, xmax, ymax))])

    print(f"rdd2022: wrote {n} synthetic image/annotation pairs -> {root}")


def generate_roboflow_seg(base: Path, n: int, rng):
    root = base / "raw_data" / "roboflow_crack_seg"
    data_yaml = {
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(ROBOFLOW_CLASS_NAMES),
        "names": ROBOFLOW_CLASS_NAMES,
    }
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "data.yaml", "w") as f:
        yaml.safe_dump(data_yaml, f)

    splits = {"train": int(n * 0.7), "valid": int(n * 0.15), "test": n - int(n * 0.7) - int(n * 0.15)}
    counter = 0
    for split, count in splits.items():
        img_dir = root / split / "images"
        label_dir = root / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for _ in range(count):
            stem = f"synthetic_{counter:03d}"
            counter += 1
            img = make_random_image(rng)
            Image.fromarray(img).save(img_dir / f"{stem}.jpg")

            cx, cy = rng.uniform(0.3, 0.7), rng.uniform(0.3, 0.7)
            r = rng.uniform(0.05, 0.15)
            poly = [
                (cx - r, cy - r / 2),
                (cx + r, cy - r / 3),
                (cx + r / 2, cy + r),
                (cx - r / 2, cy + r / 2),
            ]
            coords = " ".join(f"{x:.4f} {y:.4f}" for x, y in poly)
            (label_dir / f"{stem}.txt").write_text(f"0 {coords}\n")

    print(f"roboflow_crack_seg: wrote {n} synthetic image/label pairs across train/valid/test -> {root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Project base directory (default: phase1_dataset_prep/).",
    )
    parser.add_argument("--n-rdd", type=int, default=12)
    parser.add_argument("--n-roboflow", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)

    generate_rdd2022(args.base, args.n_rdd, rng)
    generate_roboflow_seg(args.base, args.n_roboflow, rng)


if __name__ == "__main__":
    main()
