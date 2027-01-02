"""
One-off generator for Phase1_Dataset_Preparation.ipynb. Run this whenever the
notebook content needs to change, instead of hand-editing the .ipynb JSON.
"""
import json
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))


def code(src):
    cells.append(nbf.v4.new_code_cell(src))


md(
    """\
# Phase 1 -- Dataset Acquisition & Preparation

GeoAI Road Crack Detection project -- unifies RDD2022 and the Roboflow
"Crack Segmentation Dataset" into one taxonomy, builds detection (bbox) and
segmentation (mask) training sets, splits them, and audits class balance.

Run the cells in order, top to bottom. Datasets needed in `raw_data/`:
RDD2022 (CC BY-SA 4.0) and Roboflow "Crack Segmentation Dataset"."""
)

code(
    """\
import os
import sys
import csv
import json
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml
from sklearn.model_selection import train_test_split

print("Imports OK")"""
)

md("## Bootstrap -- edit `BASE` below, then run this cell")

code(
    """\
# EDIT THIS PATH to your project folder
BASE = Path(r"phase1_dataset_prep")

BASE.mkdir(parents=True, exist_ok=True)
os.chdir(BASE)
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

print("Working directory:", Path.cwd())"""
)

md(
    """\
## Unified taxonomy

Writes `taxonomy_config.py` to disk in `BASE` (so the import below resolves
even though this is a notebook, not a package), then imports it back."""
)

code(
    '''\
%%writefile taxonomy_config.py
"""
Unified distress taxonomy and per-dataset label mappings.
"""

DATASET_LICENSES = {
    "rdd2022": "CC BY-SA 4.0 -- Arya et al., attribution required if redistributing the dataset/derivatives",
    "roboflow_crack_seg": "Check the specific license tag on the Roboflow Universe dataset page before use (varies by uploader; commonly CC BY 4.0)",
    "pavetrack_od": "CC0 1.0 Universal (Public Domain Dedication). DOI: 10.57760/sciencedb.20383.",
    "attain": "CC BY 4.0 -- Attain Lab. Attribution IS required. https://attain.aut.ac.ir/Datasets",
}

UNIFIED_CLASSES = [
    "background",
    "longitudinal_crack",
    "transverse_crack",
    "alligator_crack",
    "block_crack",
    "pothole",
    "raveling",
    "rutting",
    "patching",
]

CLASS_TO_INDEX = {name: i for i, name in enumerate(UNIFIED_CLASSES)}

RDD_LABEL_MAP = {
    "D00": "longitudinal_crack",
    "D01": "longitudinal_crack",
    "D10": "transverse_crack",
    "D11": "transverse_crack",
    "D20": "alligator_crack",
    "D40": "pothole",
    "D43": None,
    "D44": None,
}

ROBOFLOW_SEG_LABEL_MAP = {
    "crack": "longitudinal_crack",
    "Crack": "longitudinal_crack",
}

# PaveTrack's US/China regions use different YOLO class-index orderings --
# 02b resolves index -> native name itself, then looks it up here.
PAVETRACK_LABEL_MAP = {
    "crack": None,
    "pothole": "pothole",
    "patched crack": "patching",
    "patched pothole": "patching",
    "clay-patched crack": "patching",
    "alligator crack": "alligator_crack",
    "patched alligator crack": "patching",
    "manhole": None,
    "street waste": None,
    "speed bump": None,
    "puddle": None,
}

# Attain WS_V2.0 (17 distress+severity classes). "Linear crack" and
# "Weathering" dropped by deliberate decision -- see Phase 1's README.
ATTAIN_WS_V2_LABEL_MAP = {
    "alligator crack - high": "alligator_crack",
    "alligator crack - low": "alligator_crack",
    "block crack - high": "block_crack",
    "block crack - low": "block_crack",
    "faded marking - high": None,
    "faded marking - low": None,
    "lane shoulder drop-off - high": None,
    "linear crack - high": None,
    "linear crack - low": None,
    "patch and utility cut- high": "patching",
    "patch and utility cut- low": "patching",
    "pothole - high": "pothole",
    "pothole - low": "pothole",
    "raveling - high": "raveling",
    "raveling - low": "raveling",
    "weathering - high": None,
    "weathering - low": None,
}

def unified_index(dataset_label: str, mapping: dict):
    unified_name = mapping.get(dataset_label)
    if unified_name is None:
        return None
    return unified_name, CLASS_TO_INDEX[unified_name]'''
)

code(
    """\
from taxonomy_config import (
    UNIFIED_CLASSES, CLASS_TO_INDEX, DATASET_LICENSES,
    RDD_LABEL_MAP, ROBOFLOW_SEG_LABEL_MAP,
    PAVETRACK_LABEL_MAP, ATTAIN_WS_V2_LABEL_MAP, unified_index,
)

print("Unified classes:", UNIFIED_CLASSES)"""
)

md("## Step 1 -- create the working directory layout")

code(
    """\
DIRS = [
    "raw_data/rdd2022",
    "raw_data/roboflow_crack_seg",
    "unified_data/detection/images",
    "unified_data/detection/labels",
    "unified_data/segmentation/images",
    "unified_data/segmentation/labels",
    "logs",
]

for d in DIRS:
    path = BASE / d
    path.mkdir(parents=True, exist_ok=True)
    print(f"ok  {path}")

print("\\nDirectory structure ready. Extract RDD2022 into raw_data/rdd2022/ "
      "(PASCAL VOC: JPEGImages/ + Annotations/) and the Roboflow export into "
      "raw_data/roboflow_crack_seg/ (data.yaml + train/valid/test), then continue.")"""
)

md("## Step 2 -- convert RDD2022 (PASCAL VOC) to the unified taxonomy")

code(
    """\
OUT_IMAGES_DET = BASE / "unified_data/detection/images"
OUT_LABELS_DET = BASE / "unified_data/detection/labels"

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

def process_bbox_source(dataset_name, label_map, stats):
    src_dir = BASE / "raw_data" / dataset_name
    ann_dir = src_dir / "Annotations"
    img_dir = src_dir / "JPEGImages"
    if not ann_dir.exists():
        print(f"skip  {dataset_name}: no Annotations/ folder found at {ann_dir}")
        return
    xml_files = sorted(ann_dir.glob("*.xml"))
    print(f"\\n{dataset_name}: found {len(xml_files)} annotation files")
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
        shutil.copyfile(src_img, OUT_IMAGES_DET / f"{out_name}.jpg")
        tree.write(OUT_LABELS_DET / f"{out_name}.xml")
        stats["written"] += 1

bbox_stats = {"seen": 0, "dropped_empty": 0, "missing_image": 0, "written": 0}
for dataset_name, label_map in BBOX_SOURCES:
    process_bbox_source(dataset_name, label_map, bbox_stats)

print("\\n--- Detection conversion summary ---")
for k, v in bbox_stats.items():
    print(f"{k:16s}: {v}")"""
)

md(
    """\
## Step 2b -- convert PaveTrack_OD (YOLO bounding boxes) to the unified taxonomy

PaveTrack's US and China regional splits use *different* YOLO class-index
orderings (no single data.yaml ships with the dataset) -- confirmed via
the dataset's GitHub mirror's METADATA.json and cross-checked against real
label files. `PAVETRACK_LIMIT` below defaults to 50 so you can test before
running the full dataset (~51,000 images across both regions) -- set it
to `None` for the full run."""
)

code(
    """\
from PIL import Image
from xml.dom import minidom

PAVETRACK_REGION_CLASS_NAMES = {
    "us": ["crack", "pothole", "patched crack", "patched pothole", "clay-patched crack", "manhole"],
    "china": [
        "crack", "patched crack", "pothole", "patched pothole", "alligator crack",
        "patched alligator crack", "manhole", "street waste", "speed bump", "puddle",
    ],
}
PAVETRACK_IMAGE_EXT = {"us": ".png", "china": ".jpg"}
PAVETRACK_LIMIT = 50  # set to None to process every image

def parse_pavetrack_label(label_path, class_names):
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

def write_voc_xml_from_boxes(xml_path, filename, width, height, boxes):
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

pavetrack_dir = BASE / "raw_data" / "PaveTrack_OD"
pt_stats = {"seen": 0, "dropped_empty": 0, "missing_image": 0, "unreadable_image": 0, "degenerate_box": 0, "written": 0}

if not pavetrack_dir.exists():
    print(f"'{pavetrack_dir}' not found -- extract PaveTrack_OD there first (skipping Step 2b).")
else:
    for region in ["us", "china"]:
        if PAVETRACK_LIMIT and pt_stats["written"] >= PAVETRACK_LIMIT:
            break
        region_dir_candidates = [p for p in pavetrack_dir.glob("*") if p.is_dir() and p.name.lower() == region]
        if not region_dir_candidates:
            print(f"skip {region}: no '{region}' folder found under {pavetrack_dir}")
            continue
        region_dir = region_dir_candidates[0]
        class_names = PAVETRACK_REGION_CLASS_NAMES[region]
        image_ext = PAVETRACK_IMAGE_EXT[region]

        for split in ["train", "val", "test"]:
            if PAVETRACK_LIMIT and pt_stats["written"] >= PAVETRACK_LIMIT:
                break
            labels_dir = region_dir / "labels" / split
            images_dir = region_dir / "images" / split
            if not labels_dir.exists():
                continue
            label_files = sorted(labels_dir.glob("*.txt"))
            print(f"{region}/{split}: found {len(label_files)} label files")
            for label_path in label_files:
                if PAVETRACK_LIMIT and pt_stats["written"] >= PAVETRACK_LIMIT:
                    break
                pt_stats["seen"] += 1
                stem = label_path.stem
                image_path = images_dir / f"{stem}{image_ext}"
                if not image_path.exists():
                    pt_stats["missing_image"] += 1
                    continue
                boxes_norm = list(parse_pavetrack_label(label_path, class_names))
                if not boxes_norm:
                    pt_stats["dropped_empty"] += 1
                    continue
                try:
                    with Image.open(image_path) as img:
                        width, height = img.size
                except Exception:
                    pt_stats["unreadable_image"] += 1
                    continue
                boxes_px = []
                for unified_name, xc, yc, w, h in boxes_norm:
                    xmin = max(0, round((xc - w / 2) * width))
                    ymin = max(0, round((yc - h / 2) * height))
                    xmax = min(width, round((xc + w / 2) * width))
                    ymax = min(height, round((yc + h / 2) * height))
                    if xmax <= xmin or ymax <= ymin:
                        pt_stats["degenerate_box"] += 1
                        continue
                    boxes_px.append((unified_name, xmin, ymin, xmax, ymax))
                if not boxes_px:
                    pt_stats["dropped_empty"] += 1
                    continue
                out_name = f"pavetrack_od_{region}__{split}__{stem}"
                shutil.copyfile(image_path, OUT_IMAGES_DET / f"{out_name}{image_ext}")
                write_voc_xml_from_boxes(OUT_LABELS_DET / f"{out_name}.xml", f"{out_name}{image_ext}", width, height, boxes_px)
                pt_stats["written"] += 1

print("\\n--- PaveTrack_OD conversion summary ---")
for k, v in pt_stats.items():
    print(f"{k:16s}: {v}")"""
)

md(
    """\
## Step 2c -- convert Attain (WS_V2.0 variant: PASCAL VOC-style XML) to the unified taxonomy

Only the `WS_V2.0` variant (17 distress+severity classes, e.g. "Alligator
crack - High") is converted -- see `ATTAIN_WS_V2_LABEL_MAP` above for
exactly which classes map to a unified class and which are dropped
("Linear crack", "Weathering", "Faded marking", "Lane shoulder drop-off")."""
)

code(
    """\
ATTAIN_IMAGE_EXT = ".jpg"

def convert_attain_annotation(xml_path):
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

attain_src_dir = BASE / "raw_data" / "Attain" / "Attain_SMP_WS_V2.0"
attain_images_dir = attain_src_dir / "Images"
attain_labels_dir = attain_src_dir / "Labels"
attain_stats = {"seen": 0, "dropped_empty": 0, "missing_image": 0, "written": 0}

if not attain_images_dir.exists() or not attain_labels_dir.exists():
    print(f"expected {attain_images_dir} and {attain_labels_dir} -- extract Attain_SMP_WS_V2.0 there first (skipping Step 2c).")
else:
    xml_files = sorted(attain_labels_dir.glob("*.xml"))
    print(f"attain WS_V2.0: found {len(xml_files)} annotation files")
    for xml_path in xml_files:
        attain_stats["seen"] += 1
        tree = convert_attain_annotation(xml_path)
        if tree is None:
            attain_stats["dropped_empty"] += 1
            continue
        stem = xml_path.stem
        src_img = attain_images_dir / f"{stem}{ATTAIN_IMAGE_EXT}"
        if not src_img.exists():
            attain_stats["missing_image"] += 1
            continue
        out_name = f"attain_ws_v2__{stem}"
        shutil.copyfile(src_img, OUT_IMAGES_DET / f"{out_name}{ATTAIN_IMAGE_EXT}")
        root = tree.getroot()
        filename_el = root.find("filename")
        if filename_el is not None:
            filename_el.text = f"{out_name}{ATTAIN_IMAGE_EXT}"
        tree.write(OUT_LABELS_DET / f"{out_name}.xml")
        attain_stats["written"] += 1

print("\\n--- Attain WS_V2.0 conversion summary ---")
for k, v in attain_stats.items():
    print(f"{k:16s}: {v}")"""
)

md("## Step 3 -- convert Roboflow YOLO segmentation polygons to mask PNGs")

code(
    """\
OUT_IMAGES_SEG = BASE / "unified_data/segmentation/images"
# Folder must be named "labels" (not "masks") -- arcgis.learn's
# prepare_data(dataset_type="Classified_Tiles") hardcodes that name.
OUT_MASKS_SEG = BASE / "unified_data/segmentation/labels"
ROBOFLOW_SRC = BASE / "raw_data" / "roboflow_crack_seg"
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

def process_seg_split(split, stats):
    img_dir = ROBOFLOW_SRC / split / "images"
    label_dir = ROBOFLOW_SRC / split / "labels"
    data_yaml = ROBOFLOW_SRC / "data.yaml"
    if not img_dir.exists():
        print(f"skip  {split}: no images folder at {img_dir}")
        return
    class_names = load_class_names(data_yaml)
    print(f"\\n{split}: classes in source data.yaml: {class_names}")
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
        cv2.imwrite(str(OUT_IMAGES_SEG / f"{out_name}{img_path.suffix}"), img)
        cv2.imwrite(str(OUT_MASKS_SEG / f"{out_name}.png"), mask)
        stats["written"] += 1

seg_stats = {"seen": 0, "dropped_empty": 0, "dropped_class": 0,
             "bad_class_id": 0, "unreadable_image": 0, "written": 0}

if not ROBOFLOW_SRC.exists():
    print(f"'{ROBOFLOW_SRC}' not found -- download the Roboflow Crack Segmentation "
          f"Dataset (YOLOv8 segmentation export) and extract it there first.")
else:
    for split in SPLITS:
        process_seg_split(split, seg_stats)

print("\\n--- Segmentation conversion summary ---")
for k, v in seg_stats.items():
    print(f"{k:16s}: {v}")"""
)

md(
    """\
## Step 3b -- convert RoadRuttingDatasetSekilab's pixel masks to the unified taxonomy

The only segmentation-ready source found for `rutting` -- Step 3's
Roboflow source only ever covered `longitudinal_crack` at the pixel
level. Confirmed via direct inspection of the real downloaded data:
`labels/semantic_segmentation_brush_labels/labels_masks_npy/*.npy` are
clean binary arrays (0 = background, 1 = rutting) -- the sibling
`labels_masks_png/` folder is a 3-channel RGB preview render, NOT a
usable class-index mask, despite the name. Images are a mix of `.jpg`
and `.png` extensions -- confirmed real data has both."""
)

code(
    """\
RUTTING_SRC = BASE / "raw_data" / "RoadRuttingDatasetSekilab"
RUTTING_IMAGES = RUTTING_SRC / "images"
RUTTING_NPY_DIR = RUTTING_SRC / "labels" / "semantic_segmentation_brush_labels" / "labels_masks_npy"
RUTTING_INDEX = CLASS_TO_INDEX["rutting"]
RUTTING_IMAGE_EXTENSIONS = (".jpg", ".png")

def find_rutting_image(stem):
    for ext in RUTTING_IMAGE_EXTENSIONS:
        candidate = RUTTING_IMAGES / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None

def copy_rutting_image_as_rgb(src_img, out_path):
    # Normalizes to RGB rather than a raw byte-copy -- confirmed live: some
    # of this dataset's .png images are RGBA (4-band), which breaks
    # ArcGIS's ExportTrainingDataForDeepLearning (ERROR 002860) in Step 6
    # once mixed into the same accumulated output folder as the RGB-only
    # Roboflow images.
    img = Image.open(src_img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    img.save(out_path)

def npy_to_unified_mask(npy_path):
    arr = np.load(npy_path)
    values = set(np.unique(arr).tolist())
    if not values <= {0, 1}:
        return None, values
    mask = np.where(arr == 1, RUTTING_INDEX, 0).astype(np.uint8)
    return mask, values

rutting_stats = {"seen": 0, "missing_image": 0, "unexpected_values": 0, "dropped_empty": 0, "written": 0}

if not RUTTING_IMAGES.exists() or not RUTTING_NPY_DIR.exists():
    print(f"expected {RUTTING_IMAGES} and {RUTTING_NPY_DIR} -- extract RoadRuttingDatasetSekilab there first (skipping Step 3b).")
else:
    npy_files = sorted(RUTTING_NPY_DIR.glob("*.npy"))
    print(f"rutting (Sekilab): found {len(npy_files)} mask files")
    for npy_path in npy_files:
        rutting_stats["seen"] += 1
        stem = npy_path.stem
        src_img = find_rutting_image(stem)
        if src_img is None:
            rutting_stats["missing_image"] += 1
            continue
        mask, values = npy_to_unified_mask(npy_path)
        if mask is None:
            rutting_stats["unexpected_values"] += 1
            print(f"  skip {stem}: unexpected mask values {sorted(values)} (expected only 0/1)")
            continue
        if not np.any(mask):
            rutting_stats["dropped_empty"] += 1
            continue
        out_name = f"rutting_sekilab__{stem}"
        copy_rutting_image_as_rgb(src_img, OUT_IMAGES_SEG / f"{out_name}{src_img.suffix}")
        cv2.imwrite(str(OUT_MASKS_SEG / f"{out_name}.png"), mask)
        rutting_stats["written"] += 1

print("\\n--- RoadRuttingDatasetSekilab conversion summary ---")
for k, v in rutting_stats.items():
    print(f"{k:16s}: {v}")"""
)

md("## Step 4 -- stratified train/val/test split + class balance audit")

code(
    """\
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
        f.write("\\n".join(stems))

def audit_rows(dataset_part, counts):
    return [
        {"dataset_part": dataset_part, "class": cls, "instance_count": counts.get(cls, 0)}
        for cls in UNIFIED_CLASSES
    ]

def true_instance_counts_for_detection(xml_files):
    # Every <object><name> across every file -- NOT one-per-image. Counting
    # only each image's single most-frequent class (used above to stratify
    # the split -- a reasonable choice there) silently undercounts any
    # class that's frequently outnumbered by a more common class within
    # the same image -- confirmed live with Attain's block_crack/raveling.
    counts = Counter()
    for p in xml_files:
        tree = ET.parse(p)
        for obj in tree.getroot().findall("object"):
            counts[obj.find("name").text] += 1
    return counts

def true_pixel_counts_for_mask(mask_files):
    counts = Counter()
    for p in mask_files:
        mask = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        values, px_counts = np.unique(mask, return_counts=True)
        for v, c in zip(values, px_counts):
            counts[UNIFIED_CLASSES[v]] += int(c)
    return counts

DET_DIR = BASE / "unified_data/detection"
SEG_DIR = BASE / "unified_data/segmentation"
audit_rows_all = []

xml_files = sorted((DET_DIR / "labels").glob("*.xml"))
if xml_files:
    stems = [p.stem for p in xml_files]
    labels = [dominant_class_for_detection(p) for p in xml_files]
    train_s, val_s, test_s = stratified_split(stems, labels)
    write_split(DET_DIR, "train", train_s)
    write_split(DET_DIR, "val", val_s)
    write_split(DET_DIR, "test", test_s)
    audit_rows_all += audit_rows("detection", true_instance_counts_for_detection(xml_files))
    print(f"detection: {len(train_s)} train / {len(val_s)} val / {len(test_s)} test")
else:
    print("detection: no XML labels found -- check Step 2 output")

mask_files = sorted((SEG_DIR / "labels").glob("*.png"))
if mask_files:
    stems = [p.stem for p in mask_files]
    labels = [dominant_class_for_mask(p) for p in mask_files]
    train_s, val_s, test_s = stratified_split(stems, labels)
    write_split(SEG_DIR, "train", train_s)
    write_split(SEG_DIR, "val", val_s)
    write_split(SEG_DIR, "test", test_s)
    audit_rows_all += audit_rows("segmentation", true_pixel_counts_for_mask(mask_files))
    print(f"segmentation: {len(train_s)} train / {len(val_s)} val / {len(test_s)} test")
else:
    print("segmentation: no masks found -- check Step 3 output")

audit_path = BASE / "unified_data" / "dataset_audit.csv"
with open(audit_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["dataset_part", "class", "instance_count"])
    writer.writeheader()
    writer.writerows(audit_rows_all)

print(f"\\nClass balance audit written to: {audit_path}")"""
)

md(
    """\
## Step 5 -- build the arcgis.learn databunches

Only runs the `prepare_data` calls when the `arcgis` package is importable
(i.e. inside ArcGIS Pro's Python environment, or a clone of it). Outside
ArcGIS Pro this cell still runs -- it just writes `class_map.json` and tells
you to switch environments for the databunch step.

The segmentation databunch needs `unified_data/segmentation_export/` --
the output of `06_export_segmentation_training_data.py` -- NOT the raw
`unified_data/segmentation/images/+labels/` PNG pair Step 3 produces. A
hand-built PNG pair is not sufficient for
`prepare_data(dataset_type="Classified_Tiles")` no matter what the label
folder is named; confirmed live, it raises an `UnboundLocalError` inside
arcgis.learn's own source either way. If `segmentation_export/` doesn't
exist yet (i.e. you haven't run Step 6), this cell just reports that and
still succeeds for detection."""
)

code(
    """\
try:
    from arcgis.learn import prepare_data
    ARCGIS_AVAILABLE = True
except ImportError:
    ARCGIS_AVAILABLE = False
    print("arcgis package not found in this environment.")

class_map_path = BASE / "unified_data" / "class_map.json"
with open(class_map_path, "w") as f:
    json.dump({"classes": UNIFIED_CLASSES}, f, indent=2)
print(f"wrote unified taxonomy -> {class_map_path}")

SEG_EXPORT_DIR = BASE / "unified_data" / "segmentation_export"

if ARCGIS_AVAILABLE:
    if any((DET_DIR / "labels").glob("*.xml")):
        det_data = prepare_data(
            DET_DIR, batch_size=8, chip_size=500, seed=42,
            dataset_type="PASCAL_VOC_rectangles",
        )
        print("detection classes:", det_data.classes)

    if SEG_EXPORT_DIR.exists() and any(SEG_EXPORT_DIR.iterdir()):
        # Without class_mapping, arcgis.learn reports classes by the raw
        # pixel/RAT value from Step 6's export (e.g. "NoData", "1") instead
        # of our taxonomy names -- confirmed live. This overrides that.
        seg_class_mapping = {i: name for i, name in enumerate(UNIFIED_CLASSES)}
        seg_data = prepare_data(
            SEG_EXPORT_DIR, class_mapping=seg_class_mapping, batch_size=8,
            chip_size=256, seed=42, dataset_type="Classified_Tiles",
        )
        print("segmentation classes:", seg_data.classes)
    else:
        print(f"segmentation export not found at {SEG_EXPORT_DIR} -- run "
              "06_export_segmentation_training_data.py first (requires "
              "ArcGIS Pro), then re-run this cell.")

print("\\nPhase 1 complete.")"""
)

md(
    """\
## Step 6 -- export segmentation training data for ArcGIS Pro (arcpy)

`prepare_data(dataset_type="Classified_Tiles")` doesn't just want a plain
`images/`+`labels/` PNG pair (Step 3's output) -- it expects the actual
output of ArcGIS Pro's **"Export Training Data For Deep Learning"** tool
(chips plus `esri_accumulated_stats.json` and an `.emd` file), confirmed
via a live `UnboundLocalError` inside `arcgis.learn`'s own `prepare_data()`
source. A plain PNG label also isn't usable as that tool's "Input Class
Value Raster" as-is -- it needs to be flagged "thematic" with a raster
attribute table, or the tool fails with **"Error 002090: Raster is not
thematic"** (confirmed interactively in ArcGIS Pro).

This cell automates the full chain, per image/label pair, accumulating
into one combined `unified_data/segmentation_export/` folder:

    Copy Raster (PNG -> 8-bit TIFF)
    -> Build Raster Attribute Table
    -> Set Raster Properties (Data Type = Thematic)
    -> Export Training Data For Deep Learning (metadata_format=Classified_Tiles)

Requires ArcGIS Pro's Python environment (arcpy + the Image Analyst
extension). **`EXPORT_LIMIT` below defaults to 2** so you can confirm the
output looks right before processing everything -- each image can produce
multiple tiles (confirmed: one 256x256 test image produced 16 tiles at 128
stride), so a full run can use meaningfully more disk space than the
source images. Once a small run looks right, set `EXPORT_LIMIT = None` and
re-run this cell to process the whole dataset, then re-run **Step 5's**
cell to confirm the segmentation databunch now builds."""
)

code(
    """\
import shutil
import tempfile

try:
    import arcpy
    ARCPY_AVAILABLE = True
    # Without this, ArcGIS Pro adds every scratch raster this cell creates
    # (one per image/label pair -- thousands on a full run) to the active
    # map as a layer, which becomes a "broken" entry the moment the file is
    # deleted below. Purely a Contents-pane/project-file bloat issue, not a
    # correctness one, but worth avoiding on a run this size.
    arcpy.env.addOutputsToMap = False
    # ExportTrainingDataForDeepLearning honors Parallel Processing Factor --
    # left unset, it spreads work across multiple worker processes, which
    # on a run this size (one call per image, thousands of calls) showed up
    # live as dozens of accumulating "ArcGIS Pro Background Worker"
    # processes in Task Manager and an apparent hang partway through a full
    # run. "0" forces single-process execution -- slower per image, but
    # avoids that pileup. (Esri's own forums also report this tool
    # crashing on some machines when a factor *is* set, so leaving it
    # parallelized isn't a safe alternative either.)
    arcpy.env.parallelProcessingFactor = "0"
except ImportError:
    ARCPY_AVAILABLE = False
    print("arcpy not found in this environment -- this cell only runs inside "
          "ArcGIS Pro's Python environment (with the Image Analyst extension).")

EXPORT_LIMIT = 2       # set to None to process every image/label pair
EXPORT_TILE_SIZE = 256
EXPORT_STRIDE = 128

images_dir = SEG_DIR / "images"
labels_dir = SEG_DIR / "labels"
SEG_EXPORT_DIR = BASE / "unified_data" / "segmentation_export"

NODATA_SENTINEL = "255"  # outside UNIFIED_CLASSES' actual 0-8 value range

def convert_label_to_thematic_tif(label_png, scratch_dir):
    # nodata_value set explicitly -- ArcGIS otherwise treats pixel value 0
    # as a reserved "NoData" marker rather than a real class, confirmed
    # live (class 0 showed as "NoData" even with class_mapping passed).
    tif_path = scratch_dir / f"{label_png.stem}.tif"
    arcpy.management.CopyRaster(
        str(label_png), str(tif_path), pixel_type="8_BIT_UNSIGNED", nodata_value=NODATA_SENTINEL
    )
    arcpy.management.BuildRasterAttributeTable(str(tif_path), "Overwrite")
    arcpy.management.SetRasterProperties(str(tif_path), data_type="THEMATIC")
    return tif_path

def ensure_rgb_image(image_path, scratch_dir):
    # Returns image_path unchanged if already 3-band RGB; otherwise writes
    # an RGB-converted copy to scratch_dir and returns that instead.
    # ExportTrainingDataForDeepLearning appends every image/label pair into
    # the SAME output folder across the whole run, and requires every
    # image to match the band count established by the first one it
    # processed -- confirmed live: RGBA PNGs mixed in with otherwise-RGB
    # images raised ERROR 002860 ("Tool parameters are inconsistent with
    # the data you are trying to append to") partway through a full run.
    img = Image.open(image_path)
    if img.mode == "RGB":
        return image_path
    rgb_path = scratch_dir / f"{image_path.stem}_rgb.png"
    img.convert("RGB").save(rgb_path)
    return rgb_path

def export_one_pair(image_path, label_tif, out_folder, tile_size, stride):
    arcpy.ia.ExportTrainingDataForDeepLearning(
        in_raster=str(image_path),
        out_folder=str(out_folder),
        in_class_data=str(label_tif),
        image_chip_format="TIFF",
        tile_size_x=tile_size,
        tile_size_y=tile_size,
        stride_x=stride,
        stride_y=stride,
        metadata_format="Classified_Tiles",
    )

if not images_dir.exists() or not labels_dir.exists():
    print(f"expected {images_dir} and {labels_dir} -- run Steps 1-3 first.")
elif ARCPY_AVAILABLE:
    SEG_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    label_files = sorted(labels_dir.glob("*.png"))
    if EXPORT_LIMIT:
        label_files = label_files[:EXPORT_LIMIT]
    print(f"processing {len(label_files)} image/label pairs -> {SEG_EXPORT_DIR}")

    # mkdtemp (not TemporaryDirectory's context manager) because its bulk
    # delete at the end can hit PermissionError on Windows if ArcGIS still
    # holds a lock on one of the scratch rasters. Each raster is instead
    # deleted through arcpy right after use, which releases ArcGIS's own
    # lock on it; shutil.rmtree(ignore_errors=True) mops up whatever's left.
    scratch_dir = Path(tempfile.mkdtemp(prefix="phase1_seg_export_"))
    written, skipped = 0, 0
    try:
        for i, label_path in enumerate(label_files, start=1):
            stem = label_path.stem
            image_path = images_dir / f"{stem}.jpg"
            if not image_path.exists():
                image_path = images_dir / f"{stem}.png"
            if not image_path.exists():
                print(f"[{i}/{len(label_files)}] skip {stem}: no matching image found")
                skipped += 1
                continue
            label_tif = None
            try:
                label_tif = convert_label_to_thematic_tif(label_path, scratch_dir)
                export_image_path = ensure_rgb_image(image_path, scratch_dir)
                export_one_pair(export_image_path, label_tif, SEG_EXPORT_DIR, EXPORT_TILE_SIZE, EXPORT_STRIDE)
                written += 1
                print(f"[{i}/{len(label_files)}] exported {stem}")
            except Exception as exc:
                print(f"[{i}/{len(label_files)}] FAILED on {stem}: {exc}")
                skipped += 1
            finally:
                if label_tif is not None:
                    try:
                        arcpy.management.Delete(str(label_tif))
                    except Exception:
                        pass
    finally:
        try:
            arcpy.management.ClearWorkspaceCache()
        except Exception:
            pass
        shutil.rmtree(scratch_dir, ignore_errors=True)

    print(f"\\ndone: {written} exported, {skipped} skipped/failed")
    print(f"output -> {SEG_EXPORT_DIR}")
    print("Re-run Step 5's cell now to confirm the segmentation databunch builds "
          "from this export, or set EXPORT_LIMIT = None above and re-run this "
          "cell to process the full dataset.")"""
)

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.9"},
}

out_path = Path(__file__).resolve().parent / "Phase1_Dataset_Preparation.ipynb"
with open(out_path, "w") as f:
    json.dump(nb, f, indent=1)
    f.write("\n")

print(f"wrote {out_path} ({len(cells)} cells)")
