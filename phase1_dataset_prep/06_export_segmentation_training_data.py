"""
Phase 1, Step 6 -- convert the hand-built segmentation labels (plain PNGs,
class index per pixel) into a real ArcGIS "classified raster" and run
ArcGIS Pro's own Export Training Data For Deep Learning tool over every
image/label pair, accumulating into one combined export folder.

Why this step exists: arcgis.learn's prepare_data(dataset_type=
"Classified_Tiles") does not just want an images/ + labels/ folder pair --
it expects the actual output of ArcGIS Pro's "Export Training Data For Deep
Learning" tool (images/labels/ chips plus esri_accumulated_stats.json and
an .emd file). A plain PNG label also isn't usable as that tool's "Input
Class Value Raster" as-is: ArcGIS requires it to be flagged "thematic" and
have a raster attribute table (RAT), or the tool fails with
"Error 002090: Raster is not thematic." This script reproduces, per image,
the exact sequence confirmed working interactively in ArcGIS Pro:

    Copy Raster (PNG -> 8-bit TIFF)
    -> Build Raster Attribute Table
    -> Set Raster Properties (Data Type = Thematic)
    -> Export Training Data For Deep Learning (metadata_format=Classified_Tiles)

Requires ArcGIS Pro's Python environment (arcpy + the Image Analyst
extension). The arcpy.ia.ExportTrainingDataForDeepLearning call below uses
only the parameters confirmed via a successful interactive run in ArcGIS
Pro (tile size 256x256, stride 128x128, TIFF chips, default/unset
reference system, class value field, buffer radius, etc.) -- everything
not explicitly passed here is left at the tool's own default, to minimize
the chance of a wrong keyword name. If a parameter name below turns out to
be wrong, ArcGIS will raise a clear error naming it (unlike the
UnboundLocalError this whole step exists to avoid).

Usage:
    python 06_export_segmentation_training_data.py [--base BASE] [--limit N]
        [--tile-size 256] [--stride 128]

Start with --limit 2 or 3 to confirm the output folder looks right before
running it over the whole dataset -- each image can produce multiple tiles
(confirmed: one 256x256 test image produced 16 tiles with 128-stride), so
watch disk space on a full run.
"""
import argparse
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import arcpy

    ARCPY_AVAILABLE = True
    # Without this, ArcGIS Pro adds every scratch raster this script creates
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

DEFAULT_TILE_SIZE = 256
DEFAULT_STRIDE = 128


NODATA_SENTINEL = "255"  # outside UNIFIED_CLASSES' actual 0-8 value range


def convert_label_to_thematic_tif(label_png: Path, scratch_dir: Path) -> Path:
    """PNG (class index per pixel) -> 8-bit TIFF, with a raster attribute
    table built and the Data Type explicitly set to Thematic -- the exact
    sequence confirmed to clear ArcGIS's "Error 002090: Raster is not
    thematic" for the Export Training Data For Deep Learning tool.

    nodata_value is set to a sentinel outside our real class range (not
    left at CopyRaster's default) because ArcGIS otherwise treats pixel
    value 0 as a reserved "NoData" marker rather than a real class --
    confirmed live: prepare_data reported class 0 as "NoData" instead of
    "background" even with class_mapping={0: "background", ...} passed,
    since arcgis.learn never gets the chance to apply that mapping to
    pixels ArcGIS has already classified as NoData."""
    tif_path = scratch_dir / f"{label_png.stem}.tif"
    arcpy.management.CopyRaster(
        str(label_png), str(tif_path), pixel_type="8_BIT_UNSIGNED", nodata_value=NODATA_SENTINEL
    )
    arcpy.management.BuildRasterAttributeTable(str(tif_path), "Overwrite")
    arcpy.management.SetRasterProperties(str(tif_path), data_type="THEMATIC")
    return tif_path


def ensure_rgb_image(image_path: Path, scratch_dir: Path) -> Path:
    """Returns image_path unchanged if it's already 3-band RGB; otherwise
    writes an RGB-converted copy to scratch_dir and returns that instead.

    ExportTrainingDataForDeepLearning appends every image/label pair into
    the SAME output folder across the whole run, and requires every image
    to match the band count established by the first one it processed --
    confirmed live: a handful of RGBA PNGs mixed in with otherwise-RGB
    images raised ERROR 002860 ("Tool parameters are inconsistent with
    the data you are trying to append to") partway through a 4,529-image
    run. 03b_convert_rutting.py now normalizes to RGB at conversion time
    for its own source, but this is a generic safety net here too, for
    any current or future segmentation source."""
    try:
        from PIL import Image
    except ImportError:
        return image_path  # can't check -- arcgis will raise its own clear error if this matters
    img = Image.open(image_path)
    if img.mode == "RGB":
        return image_path
    rgb_path = scratch_dir / f"{image_path.stem}_rgb.png"
    img.convert("RGB").save(rgb_path)
    return rgb_path


def export_one_pair(image_path: Path, label_tif: Path, out_folder: Path, tile_size: int, stride: int):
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


def main(base: Path, limit: int, tile_size: int, stride: int):
    seg_dir = base / "unified_data" / "segmentation"
    images_dir = seg_dir / "images"
    labels_dir = seg_dir / "labels"
    out_folder = base / "unified_data" / "segmentation_export"

    if not images_dir.exists() or not labels_dir.exists():
        print(f"expected {images_dir} and {labels_dir} -- run Phase 1's earlier steps first.")
        return

    if not ARCPY_AVAILABLE:
        print(
            "arcpy not found in this environment. This step only runs inside "
            "ArcGIS Pro's Python environment (with the Image Analyst extension)."
        )
        return

    out_folder.mkdir(parents=True, exist_ok=True)

    label_files = sorted(labels_dir.glob("*.png"))
    if limit:
        label_files = label_files[:limit]
    print(f"processing {len(label_files)} image/label pairs -> {out_folder}")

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
                export_one_pair(export_image_path, label_tif, out_folder, tile_size, stride)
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

    print(f"\ndone: {written} exported, {skipped} skipped/failed")
    print(f"output -> {out_folder}")
    print(
        "Point Phase 2's segmentation training at this folder (it's the real "
        "arcgis.learn-compatible export) -- see phase2_model_training/training_config.py."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N image/label pairs -- use this to test before running the full dataset.",
    )
    parser.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE)
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    args = parser.parse_args()
    main(args.base, args.limit, args.tile_size, args.stride)
