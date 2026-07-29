"""
Phase 1, Step 2 -- convert RDD2022 (PASCAL VOC) annotations to the unified
distress taxonomy and copy the matching images into unified_data/detection/.

Expects, under <base>/raw_data/rdd2022/:
    JPEGImages/*.jpg
    Annotations/*.xml

Usage:
    python 02_convert_rdd2022.py [--base BASE]
"""
import argparse
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from taxonomy_config import RDD_LABEL_MAP, unified_index

BBOX_SOURCES = [
    ("rdd2022", RDD_LABEL_MAP),
]


def convert_one_annotation(xml_path, label_map):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    kept_any = False
    for obj in list(root.findall("object")):
        name_el = obj.find("name")
        raw_label = name_el.text.strip()
        result = unified_index(raw_label, label_map)
        if result is None:
            root.remove(obj)
            continue
        unified_name, _ = result
        name_el.text = unified_name
        kept_any = True
    return tree if kept_any else None


def process_bbox_source(base, dataset_name, label_map, out_images, out_labels, stats):
    src_dir = base / "raw_data" / dataset_name
    ann_dir = src_dir / "Annotations"
    img_dir = src_dir / "JPEGImages"
    if not ann_dir.exists():
        print(f"skip  {dataset_name}: no Annotations/ folder found at {ann_dir}")
        return
    xml_files = sorted(ann_dir.glob("*.xml"))
    print(f"\n{dataset_name}: found {len(xml_files)} annotation files")
    for xml_path in xml_files:
        tree = convert_one_annotation(xml_path, label_map)
        stats["seen"] += 1
        if tree is None:
            stats["dropped_empty"] += 1
            continue
        img_name = xml_path.stem + ".jpg"
        src_img = img_dir / img_name
        if not src_img.exists():
            stats["missing_image"] += 1
            continue
        out_name = f"{dataset_name}__{xml_path.stem}"
        shutil.copyfile(src_img, out_images / f"{out_name}.jpg")
        tree.write(out_labels / f"{out_name}.xml")
        stats["written"] += 1


def main(base: Path):
    out_images = base / "unified_data/detection/images"
    out_labels = base / "unified_data/detection/labels"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    stats = {"seen": 0, "dropped_empty": 0, "missing_image": 0, "written": 0}
    for dataset_name, label_map in BBOX_SOURCES:
        process_bbox_source(base, dataset_name, label_map, out_images, out_labels, stats)

    print("\n--- Detection conversion summary ---")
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
