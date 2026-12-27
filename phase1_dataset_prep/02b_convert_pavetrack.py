"""
Phase 1, Step 2b -- convert PaveTrack_OD (YOLO bounding boxes) to the
unified taxonomy, as PASCAL VOC XML (the same format RDD2022 uses), written
into the same unified_data/detection/ folder so both sources accumulate
together.

PaveTrack's US and China regional splits use DIFFERENT YOLO class-index
orderings -- there is no single data.yaml shipped with the dataset. The
index -> native-name mapping below was confirmed via the GitHub mirror's
METADATA.json (large-road-damage-datalake/pavetrack-object-detection) and
cross-checked directly against real label files from both regions (e.g.
US class 0/2 -> "crack"/"patched crack"; China class 1/7 ->
"patched crack"/"street waste" -- both consistent with sample files
inspected before writing this script).

Expects, under <base>/raw_data/PaveTrack_OD/:
    US/images/{train,val,test}/*.png,   US/labels/{train,val,test}/*.txt
    China/images/{train,val,test}/*.jpg, China/labels/{train,val,test}/*.txt

License: CC0 1.0 Universal (Public Domain Dedication) -- confirmed against
both the Science Data Bank record and the Stanford DataWorks catalog
listing. See taxonomy_config.py's DATASET_LICENSES.

Usage:
    python 02b_convert_pavetrack.py [--base BASE] [--region {us,china,both}] [--limit N]

Start with --limit for a quick test before running the full dataset
(~51,000 images across both regions).
"""
import argparse
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.dom import minidom

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from taxonomy_config import PAVETRACK_LABEL_MAP, unified_index  # noqa: E402

REGION_CLASS_NAMES = {
    "us": ["crack", "pothole", "patched crack", "patched pothole", "clay-patched crack", "manhole"],
    "china": [
        "crack", "patched crack", "pothole", "patched pothole", "alligator crack",
        "patched alligator crack", "manhole", "street waste", "speed bump", "puddle",
    ],
}
IMAGE_EXTENSION_BY_REGION = {"us": ".png", "china": ".jpg"}
SPLITS = ["train", "val", "test"]


def parse_yolo_label(label_path: Path, class_names: list):
    """Yields (unified_name, xc, yc, w, h) in normalized [0,1] coords for
    every line whose class maps to a real unified class (others dropped)."""
    with open(label_path) as f:
        lines = [l.strip() for l in f if l.strip()]
    for line in lines:
        parts = line.split()
        class_id = int(parts[0])
        xc, yc, w, h = (float(v) for v in parts[1:5])
        if class_id >= len(class_names):
            continue
        native_name = class_names[class_id].strip().lower()
        result = unified_index(native_name, PAVETRACK_LABEL_MAP)
        if result is None:
            continue
        unified_name, _ = result
        yield unified_name, xc, yc, w, h


def write_voc_xml(xml_path: Path, filename: str, width: int, height: int, boxes):
    annotation = ET.Element("annotation")
    ET.SubElement(annotation, "filename").text = filename
    size = ET.SubElement(annotation, "size")
    ET.SubElement(size, "width").text = str(width)
    ET.SubElement(size, "height").text = str(height)
    ET.SubElement(size, "depth").text = "3"
    for unified_name, xmin, ymin, xmax, ymax in boxes:
        obj = ET.SubElement(annotation, "object")
        ET.SubElement(obj, "name").text = unified_name
        bnd = ET.SubElement(obj, "bndbox")
        ET.SubElement(bnd, "xmin").text = str(xmin)
        ET.SubElement(bnd, "ymin").text = str(ymin)
        ET.SubElement(bnd, "xmax").text = str(xmax)
        ET.SubElement(bnd, "ymax").text = str(ymax)
    xml_str = minidom.parseString(ET.tostring(annotation)).toprettyxml(indent="  ")
    xml_path.write_text(xml_str)


def process_region(base: Path, region: str, out_images: Path, out_labels: Path, limit, stats):
    region_dir_candidates = [p for p in base.glob("*") if p.is_dir() and p.name.lower() == region]
    if not region_dir_candidates:
        print(f"skip {region}: no '{region}' folder found under {base}")
        return
    region_dir = region_dir_candidates[0]
    class_names = REGION_CLASS_NAMES[region]
    image_ext = IMAGE_EXTENSION_BY_REGION[region]

    for split in SPLITS:
        if limit and stats["written"] >= limit:
            return
        labels_dir = region_dir / "labels" / split
        images_dir = region_dir / "images" / split
        if not labels_dir.exists():
            print(f"skip {region}/{split}: no labels folder at {labels_dir}")
            continue

        label_files = sorted(labels_dir.glob("*.txt"))
        print(f"\n{region}/{split}: found {len(label_files)} label files")
        for label_path in label_files:
            if limit and stats["written"] >= limit:
                return
            stats["seen"] += 1
            stem = label_path.stem
            image_path = images_dir / f"{stem}{image_ext}"
            if not image_path.exists():
                stats["missing_image"] += 1
                continue

            boxes_norm = list(parse_yolo_label(label_path, class_names))
            if not boxes_norm:
                stats["dropped_empty"] += 1
                continue

            try:
                with Image.open(image_path) as img:
                    width, height = img.size
            except Exception:
                stats["unreadable_image"] += 1
                continue

            boxes_px = []
            for unified_name, xc, yc, w, h in boxes_norm:
                xmin = max(0, round((xc - w / 2) * width))
                ymin = max(0, round((yc - h / 2) * height))
                xmax = min(width, round((xc + w / 2) * width))
                ymax = min(height, round((yc + h / 2) * height))
                if xmax <= xmin or ymax <= ymin:
                    stats["degenerate_box"] += 1
                    continue
                boxes_px.append((unified_name, xmin, ymin, xmax, ymax))

            if not boxes_px:
                stats["dropped_empty"] += 1
                continue

            out_name = f"pavetrack_od_{region}__{split}__{stem}"
            shutil.copyfile(image_path, out_images / f"{out_name}{image_ext}")
            write_voc_xml(out_labels / f"{out_name}.xml", f"{out_name}{image_ext}", width, height, boxes_px)
            stats["written"] += 1


def main(base: Path, region: str, limit):
    pavetrack_dir = base / "raw_data" / "PaveTrack_OD"
    out_images = base / "unified_data/detection/images"
    out_labels = base / "unified_data/detection/labels"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    if not pavetrack_dir.exists():
        print(f"'{pavetrack_dir}' not found -- extract PaveTrack_OD there first.")
        return

    regions = ["us", "china"] if region == "both" else [region]
    stats = {
        "seen": 0,
        "dropped_empty": 0,
        "missing_image": 0,
        "unreadable_image": 0,
        "degenerate_box": 0,
        "written": 0,
    }
    for r in regions:
        process_region(pavetrack_dir, r, out_images, out_labels, limit, stats)

    print("\n--- PaveTrack_OD conversion summary ---")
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
    parser.add_argument("--region", choices=["us", "china", "both"], default="both")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Stop after this many images written in total -- use this to test before running the full dataset.",
    )
    args = parser.parse_args()
    main(args.base, args.region, args.limit)
