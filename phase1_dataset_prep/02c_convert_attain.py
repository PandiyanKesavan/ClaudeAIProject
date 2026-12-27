"""
Phase 1, Step 2c -- convert Attain (WS_V2.0 variant: PASCAL VOC-style XML,
17 distress+severity classes) to the unified taxonomy, written into the
same unified_data/detection/ folder RDD2022/PaveTrack use.

Only the WS_V2.0 variant is converted here -- Attain also ships OS_V1.0
(polygon segmentation, 2 classes) and WS_V1.0 (YOLO bbox, 16 classes, with
inconsistent class-name casing observed), both deliberately out of scope
for now. See taxonomy_config.py's ATTAIN_WS_V2_LABEL_MAP for exactly which
of WS_V2.0's 17 classes map to a unified class and which are dropped
(generic "linear crack", "weathering", and non-distress classes like
"faded marking").

Expects, under <base>/raw_data/Attain/Attain_SMP_WS_V2.0/:
    Images/*.jpg
    Labels/*.xml   (PASCAL VOC format, <object><name> e.g. "Alligator crack - High")

No train/val/test split subfolders expected -- Attain ships as one flat
pool; 04_split_and_audit.py does the stratified split afterward, same as
every other source here.

License: CC BY 4.0 -- Attain Lab. Attribution IS required if you share or
redistribute this dataset or derivatives -- see taxonomy_config.py's
DATASET_LICENSES.

Usage:
    python 02c_convert_attain.py [--base BASE] [--limit N]
"""
import argparse
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from taxonomy_config import ATTAIN_WS_V2_LABEL_MAP, unified_index  # noqa: E402

IMAGE_EXTENSION = ".jpg"


def convert_one_annotation(xml_path: Path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    kept_any = False
    for obj in list(root.findall("object")):
        name_el = obj.find("name")
        if name_el is None or name_el.text is None:
            root.remove(obj)
            continue
        raw_label = name_el.text.strip().lower()
        result = unified_index(raw_label, ATTAIN_WS_V2_LABEL_MAP)
        if result is None:
            root.remove(obj)
            continue
        unified_name, _ = result
        name_el.text = unified_name
        kept_any = True
    return tree if kept_any else None


def main(base: Path, limit):
    src_dir = base / "raw_data" / "Attain" / "Attain_SMP_WS_V2.0"
    images_dir = src_dir / "Images"
    labels_dir = src_dir / "Labels"
    out_images = base / "unified_data/detection/images"
    out_labels = base / "unified_data/detection/labels"

    if not images_dir.exists() or not labels_dir.exists():
        print(f"expected {images_dir} and {labels_dir} -- extract Attain_SMP_WS_V2.0 there first.")
        return

    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    xml_files = sorted(labels_dir.glob("*.xml"))
    if limit:
        xml_files = xml_files[:limit]
    print(f"attain WS_V2.0: found {len(xml_files)} annotation files")

    stats = {"seen": 0, "dropped_empty": 0, "missing_image": 0, "written": 0}
    for xml_path in xml_files:
        stats["seen"] += 1
        tree = convert_one_annotation(xml_path)
        if tree is None:
            stats["dropped_empty"] += 1
            continue

        stem = xml_path.stem
        src_img = images_dir / f"{stem}{IMAGE_EXTENSION}"
        if not src_img.exists():
            stats["missing_image"] += 1
            continue

        out_name = f"attain_ws_v2__{stem}"
        shutil.copyfile(src_img, out_images / f"{out_name}{IMAGE_EXTENSION}")
        # Keep <filename> consistent with the renamed/copied image.
        root = tree.getroot()
        filename_el = root.find("filename")
        if filename_el is not None:
            filename_el.text = f"{out_name}{IMAGE_EXTENSION}"
        tree.write(out_labels / f"{out_name}.xml")
        stats["written"] += 1

    print("\n--- Attain WS_V2.0 conversion summary ---")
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
        help="Only process the first N annotation files -- use this to test before running the full dataset.",
    )
    args = parser.parse_args()
    main(args.base, args.limit)
