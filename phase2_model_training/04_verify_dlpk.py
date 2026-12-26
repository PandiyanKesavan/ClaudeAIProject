"""
Phase 2, Step 4 -- confirm the Deep Learning Package (.dlpk) exists for each
trained model.

No new packaging step is actually needed: arcgis.learn's model.save() (used
by 01_train_detection_model.py / 02_train_segmentation_model.py) creates the
Esri Model Definition (.emd) and the Deep Learning Package (.dlpk zip)
together, as one operation -- confirmed via research, since this script's
author could not find a separately-documented, scriptable arcpy tool for
"packaging" a model after the fact (ArcGIS Pro's Share tab has a "Deep
Learning" option for *publishing* a package to ArcGIS Online/Enterprise,
but that's a different thing from producing the local .dlpk in the first
place).

This script just looks in MODELS_DIR for each configured model and reports
whether its .dlpk is there, so you have a definite answer instead of
guessing. The .dlpk is what you point ArcGIS Pro's native "Detect Objects
Using Deep Learning" / "Classify Pixels Using Deep Learning" geoprocessing
tools at, or what you'd use with the Share tab's Deep Learning option to
publish the model.

Usage:
    python 04_verify_dlpk.py [--models-dir PATH]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from training_config import DETECTION, SEGMENTATION, MODELS_DIR  # noqa: E402


def check_model(model_name: str, models_dir: Path):
    model_dir = models_dir / model_name
    if not model_dir.exists():
        print(f"{model_name:24s} not trained yet -- model_dir does not exist: {model_dir}")
        return

    dlpk_files = sorted(model_dir.glob("*.dlpk"))
    emd_files = sorted(model_dir.glob("*.emd"))

    if dlpk_files:
        for dlpk in dlpk_files:
            size_mb = dlpk.stat().st_size / (1024 * 1024)
            print(f"{model_name:24s} .dlpk found -> {dlpk}  ({size_mb:.1f} MB)")
    elif emd_files:
        print(
            f"{model_name:24s} trained (.emd present) but NO .dlpk found in {model_dir}. "
            "Check that save_inference_file wasn't set to False, and that your "
            "arcgis Python API version actually packages a .dlpk on save() -- "
            "if not, use ArcGIS Pro's Share tab -> Deep Learning option on the "
            f".emd file ({emd_files[0].name}) to package it manually."
        )
    else:
        print(f"{model_name:24s} model_dir exists but has no .emd or .dlpk: {model_dir}")


def main(models_dir: Path):
    print(f"checking {models_dir}\n")
    check_model(DETECTION["model_name"], models_dir)
    check_model(SEGMENTATION["model_name"], models_dir)
    print(
        "\nPoint ArcGIS Pro's \"Detect Objects Using Deep Learning\" "
        "(detector) or \"Classify Pixels Using Deep Learning\" (segmenter) "
        "tools at a .dlpk to run native inference, or use the Share tab's "
        "Deep Learning option to publish one to ArcGIS Online/Enterprise."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args()
    main(args.models_dir)
