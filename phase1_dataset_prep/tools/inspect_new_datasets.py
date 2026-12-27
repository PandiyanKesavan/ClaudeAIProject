"""
One-off inspector for new dataset sources (PaveTrack_OD, Attain) -- surveys
folder structure, file counts, image extensions, and samples label/doc
files, so the real Phase 1 conversion scripts can be written from confirmed
facts instead of guesses.

No dependencies beyond the Python standard library.

Usage:
    python inspect_new_datasets.py --pavetrack "C:/path/to/PaveTrack_OD" --attain "C:/path/to/Attain"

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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pavetrack", type=Path, required=True, help="Path to the extracted PaveTrack_OD folder.")
    parser.add_argument("--attain", type=Path, required=True, help="Path to the extracted Attain folder.")
    args = parser.parse_args()

    inspect_pavetrack(args.pavetrack)
    inspect_attain(args.attain)

    header("DONE -- paste everything above back to Claude")


if __name__ == "__main__":
    main()
