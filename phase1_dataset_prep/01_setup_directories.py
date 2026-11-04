"""
Phase 1, Step 1 -- create the working directory layout.

Usage:
    python 01_setup_directories.py [--base BASE]

By default BASE is this script's own folder, so raw_data/ and unified_data/
end up alongside the other Phase 1 scripts. Pass --base to target a
different project folder instead.
"""
import argparse
from pathlib import Path

DIRS = [
    "raw_data/rdd2022",
    "raw_data/roboflow_crack_seg",
    "unified_data/detection/images",
    "unified_data/detection/labels",
    "unified_data/segmentation/images",
    "unified_data/segmentation/labels",
    "logs",
]


def main(base: Path):
    for d in DIRS:
        path = base / d
        path.mkdir(parents=True, exist_ok=True)
        print(f"ok  {path}")

    print(
        "\nDirectory structure ready. Extract RDD2022 into raw_data/rdd2022/ "
        "(PASCAL VOC: JPEGImages/ + Annotations/) and the Roboflow export into "
        "raw_data/roboflow_crack_seg/ (data.yaml + train/valid/test), then continue "
        "with 02_convert_rdd2022.py."
    )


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
