"""
One-off inspector for new dataset sources (PaveTrack_OD, Attain,
RoadRuttingDatasetSekilab) -- surveys folder structure, file counts, image
extensions, and samples label/doc files, so the real Phase 1 conversion
scripts can be written from confirmed facts instead of guesses.

No dependencies beyond the Python standard library.

Usage (any subset of the three paths -- all are optional):
    python inspect_new_datasets.py --pavetrack "C:/path/to/PaveTrack_OD" --attain "C:/path/to/Attain" --rutting "C:/path/to/RoadRuttingDatasetSekilab"

Paste the full printed output back.
"""
import argparse
from collections import Counter
from pathlib import Path

MAX_SAMPLE_LINES = 15
MAX_SAMPLE_CHARS = 1500
DOC_NAME_HINTS = ("readme", "classes", "data.yaml", "metadata", "license")
# .txt deliberately excluded -- YOLO label files are also .txt, which would
# otherwise false-positive-match every label file as "documentation". Files
# named like "classes.txt"/"readme.txt" are still caught via DOC_NAME_HINTS.
DOC_EXTENSIONS = {".md", ".yaml", ".yml", ".json"}
ANNOTATION_LIKE_EXTENSIONS = {".txt", ".xml", ".json", ".csv", ".html", ".htm", ".yaml", ".yml"}


def header(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def tree(root: Path, max_depth=5):
    if not root.exists():
        print(f"  [NOT FOUND] {root}")
        return
    for path in sorted(root.rglob("*")):
        if not path.is_dir():
            continue
        rel = path.relative_to(root)
        depth = len(rel.parts)
        if depth > max_depth:
            continue
        print("  " * depth + f"{path.name}/")


def ext_counts(folder: Path):
    counts = Counter()
    if not folder.exists():
        return counts
    for p in folder.rglob("*"):
        if p.is_file():
            counts[p.suffix.lower()] += 1
    return counts


def find_doc_files(root: Path, limit=20):
    found = []
    if not root.exists():
        return found
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        name = p.name.lower()
        if p.suffix.lower() in DOC_EXTENSIONS or any(hint in name for hint in DOC_NAME_HINTS):
            found.append(p)
        if len(found) >= limit:
            break
    return found


def sample_text(path: Path, max_lines=MAX_SAMPLE_LINES, max_chars=MAX_SAMPLE_CHARS):
    try:
        text = path.read_text(errors="replace")
    except Exception as exc:
        return f"  [could not read: {exc}]"
    sample = "\n".join(text.splitlines()[:max_lines])
    if len(sample) > max_chars:
        sample = sample[:max_chars] + "\n... [truncated]"
    return sample


def inspect_pavetrack(base: Path):
    header(f"PAVETRACK_OD: {base}")
    if not base.exists():
        print(f"  [NOT FOUND] {base}")
        return

    print("\n-- folder structure (up to depth 5) --")
    tree(base, max_depth=5)

    print("\n-- documentation / class-mapping files found anywhere under this folder --")
    docs = find_doc_files(base)
    print("  (none found)" if not docs else "")
    for d in docs:
        print(f"  {d.relative_to(base)}")

    region_dirs = sorted({p for p in base.rglob("*") if p.is_dir() and p.name.lower() in ("us", "china")})
    if not region_dirs:
        print("\n  [no 'US' or 'China' region folder found anywhere -- check the path]")
    for region_dir in region_dirs:
        print(f"\n-- region: {region_dir.relative_to(base)} --")
        images_dir = region_dir / "images"
        labels_dir = region_dir / "labels"
        for split in ("train", "val", "test"):
            split_images = images_dir / split
            split_labels = labels_dir / split
            img_files = sorted(split_images.glob("*")) if split_images.exists() else []
            lbl_files = sorted(split_labels.glob("*")) if split_labels.exists() else []
            print(f"  {split}: {len(img_files)} images, {len(lbl_files)} label files")
            if img_files:
                print(f"    image extensions: {dict(Counter(p.suffix.lower() for p in img_files))}")
            if lbl_files:
                sample_label = lbl_files[0]
                print(f"    sample label file: {sample_label.name}")
                print(f"    content:\n{sample_text(sample_label)}")
                stem = sample_label.stem
                matches = [p for p in img_files if p.stem == stem]
                print(f"    matching image: {matches[0].name}" if matches else f"    [no matching image for stem '{stem}']")


def inspect_attain(base: Path):
    header(f"ATTAIN: {base}")
    if not base.exists():
        print(f"  [NOT FOUND] {base}")
        return

    subfolders = sorted(p for p in base.iterdir() if p.is_dir())
    print(f"\nfound {len(subfolders)} top-level subfolders: {[s.name for s in subfolders]}")

    for sf in subfolders:
        header(f"  subfolder: {sf.name}")

        print("\n  -- folder structure (up to depth 4) --")
        tree(sf, max_depth=4)

        print("\n  -- file extension counts (all files under this subfolder) --")
        for ext, count in ext_counts(sf).most_common(20):
            print(f"    {ext or '(no extension)'}: {count}")

        print("\n  -- documentation / class-mapping files found --")
        docs = find_doc_files(sf)
        print("    (none found)" if not docs else "")
        for d in docs:
            print(f"    {d.relative_to(sf)}")

        print("\n  -- sample content of annotation-like files (one per extension type) --")
        seen_ext = set()
        for p in sf.rglob("*"):
            if p.is_file() and p.suffix.lower() in ANNOTATION_LIKE_EXTENSIONS:
                if p.suffix.lower() in seen_ext:
                    continue
                seen_ext.add(p.suffix.lower())
                print(f"    sample {p.suffix.lower()} file: {p.relative_to(sf)}")
                print(f"    {sample_text(p)}\n")


def inspect_mask_png(path: Path, max_values=20):
    """If PIL/numpy are available, report the unique pixel values in a PNG
    (a real segmentation mask has few unique values -- one per class -- a
    regular RGB photo has thousands). Skips silently if PIL isn't
    installed; that's fine, this is just a bonus check."""
    try:
        from PIL import Image
        import numpy as np
    except ImportError:
        print("    [PIL/numpy not installed -- skipping pixel value check; pip install pillow numpy]")
        return
    try:
        arr = np.array(Image.open(path))
    except Exception as exc:
        print(f"    [could not open as image: {exc}]")
        return
    print(f"    shape: {arr.shape}, dtype: {arr.dtype}")
    if arr.ndim == 2:
        values, counts = np.unique(arr, return_counts=True)
        print(f"    unique pixel values ({len(values)} total, showing up to {max_values}):")
        for v, c in list(zip(values, counts))[:max_values]:
            print(f"      {v}: {c} px")
    else:
        print(f"    [not single-channel -- {arr.shape[-1]} channels, likely an RGB photo not a mask]")


def inspect_rutting(base: Path):
    header(f"ROAD RUTTING (Sekilab): {base}")
    if not base.exists():
        print(f"  [NOT FOUND] {base}")
        return

    print("\n-- folder structure (up to depth 5) --")
    tree(base, max_depth=5)

    print("\n-- file extension counts (all files under this folder) --")
    for ext, count in ext_counts(base).most_common(20):
        print(f"  {ext or '(no extension)'}: {count}")

    print("\n-- documentation / class-mapping files found --")
    docs = find_doc_files(base)
    print("  (none found)" if not docs else "")
    for d in docs:
        print(f"  {d.relative_to(base)}")

    print("\n-- sample content of annotation-like files (one per extension type) --")
    seen_ext = set()
    for p in sorted(base.rglob("*")):
        if p.is_file() and p.suffix.lower() in ANNOTATION_LIKE_EXTENSIONS:
            if p.suffix.lower() in seen_ext:
                continue
            seen_ext.add(p.suffix.lower())
            print(f"  sample {p.suffix.lower()} file: {p.relative_to(base)}")
            print(f"  {sample_text(p)}\n")

    print("-- candidate mask PNGs (folders with 'mask'/'label'/'seg'/'gt' in the name) --")
    mask_dirs = sorted(
        {p for p in base.rglob("*") if p.is_dir() and any(h in p.name.lower() for h in ("mask", "label", "seg", "gt"))}
    )
    if not mask_dirs:
        print("  [none found by name -- every PNG folder will be checked below instead]")
        mask_dirs = sorted({p.parent for p in base.rglob("*.png")})
    for d in mask_dirs[:5]:
        pngs = sorted(d.glob("*.png"))
        if not pngs:
            continue
        print(f"\n  folder: {d.relative_to(base)}  ({len(pngs)} PNGs)")
        print(f"  checking first file: {pngs[0].name}")
        inspect_mask_png(pngs[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pavetrack", type=Path, default=None, help="Path to the extracted PaveTrack_OD folder.")
    parser.add_argument("--attain", type=Path, default=None, help="Path to the extracted Attain folder.")
    parser.add_argument("--rutting", type=Path, default=None, help="Path to the extracted RoadRuttingDatasetSekilab folder.")
    args = parser.parse_args()

    if not any([args.pavetrack, args.attain, args.rutting]):
        print("Pass at least one of --pavetrack / --attain / --rutting")
        return

    if args.pavetrack:
        inspect_pavetrack(args.pavetrack)
    if args.attain:
        inspect_attain(args.attain)
    if args.rutting:
        inspect_rutting(args.rutting)

    header("DONE -- paste everything above back to Claude")


if __name__ == "__main__":
    main()
