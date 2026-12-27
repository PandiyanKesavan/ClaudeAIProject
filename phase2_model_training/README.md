# Phase 2 — Model Training

Trains the two models Phase 1's unified dataset was built for:

- **Detection** — `SingleShotDetector` (arcgis.learn), trained on
  `unified_data/detection/` (PASCAL VOC bounding boxes)
- **Segmentation** — `UnetClassifier` (arcgis.learn), trained on
  `unified_data/segmentation_export/` (ArcGIS Pro's real deep-learning
  export — see below, **not** the raw `unified_data/segmentation/` PNGs)

Both ultimately come from Phase 1's `unified_data/` output and share its
taxonomy (`background`, `longitudinal_crack`, `transverse_crack`,
`alligator_crack`, `block_crack`, `pothole`, `raveling`, `rutting`,
`patching`). Condition ranking (pavement scoring) and distress-type
reporting are downstream of these models and not part of this phase.

## Important: segmentation needs a real ArcGIS export, not just PNGs

`arcgis.learn.prepare_data(dataset_type="Classified_Tiles")` does not just
want an `images/` + `labels/` folder of matching PNGs (Phase 1's
`unified_data/segmentation/` output) — it expects the actual output of
ArcGIS Pro's **"Export Training Data For Deep Learning"** tool: chips plus
`esri_accumulated_stats.json` and an `.emd` file. Confirmed two ways,
live, in ArcGIS Pro:

1. Pointing `prepare_data` straight at `images/`+`labels/` PNGs (even once
   correctly named `labels`, not `masks` — see below) raised
   `UnboundLocalError: cannot access local variable 'right'` inside
   `arcgis.learn`'s own `prepare_data()` source.
2. Feeding a plain PNG label into **Export Training Data For Deep
   Learning**'s "Input Class Value Raster" as-is fails with **Error
   002090: Raster is not thematic** — ArcGIS requires a classified raster
   with a raster attribute table (RAT) and an explicit `Thematic` data
   type, not an arbitrary PNG.

Phase 1's `06_export_segmentation_training_data.py` handles both: for each
image/label pair it runs `Copy Raster` (PNG → 8-bit TIFF) → `Build Raster
Attribute Table` → `Set Raster Properties` (`Data Type = Thematic`) → `arcpy.ia.ExportTrainingDataForDeepLearning`
(confirmed working with 256×256 tiles, 128×128 stride, TIFF chips),
accumulating every image into one combined `unified_data/segmentation_export/`
folder. **Run that script (in ArcGIS Pro) before segmentation training** —
see `phase1_dataset_prep/README.md` for details.

(Earlier, smaller finding along the way, also fixed: the PNG folder itself
needed to be named `labels`, not `masks` — `prepare_data` hardcodes that
name when looking for the label-raster folder sibling to `images/`. Phase
1's `unified_data/segmentation/labels/` reflects that, and remains in
place as Step 6's *input* — it's just no longer what Phase 2 trains from
directly.)

**Third finding, also fixed**: without `class_mapping`, `prepare_data`
reports segmentation classes by the raw pixel/RAT value Step 6's export
assigned (e.g. `['NoData', '1']`) instead of our taxonomy names — confirmed
live. `training_config.py`'s `SEGMENTATION_CLASS_MAPPING` (`{0:
"background", 1: "longitudinal_crack", ...}`) is now passed to every
segmentation `prepare_data()` call to fix that.

**Fourth finding, also fixed**: even with `class_mapping` passed, class 0
still showed as `'NoData'` instead of `'background'` — confirmed live
(`['NoData', 'longitudinal_crack']`). ArcGIS treats pixel value 0 as a
reserved "NoData" marker on single-band rasters by default, so those
pixels never reach `class_mapping` at all. Phase 1's
`06_export_segmentation_training_data.py` now passes an explicit
`nodata_value="255"` (outside the real 0-8 class range) to `CopyRaster`,
so pixel value 0 is treated as a genuine class. **This requires a clean
re-export** — delete any existing `unified_data/segmentation_export/`
before re-running Step 6, since rasters exported before this fix still
have the old (incorrect) NoData assignment baked in.

Separately: with the current data sources, segmentation training data
only ever contains 2 of
the 9 unified classes (`background` and `longitudinal_crack`) — the
Roboflow Crack Segmentation Dataset only labels generic cracks; the other
7 classes (`alligator_crack`, `pothole`, etc.) only exist in RDD2022's
detection labels, not in any segmentation mask source. That's a data
limitation, not a bug — the segmenter can only learn binary
crack/no-crack segmentation until a segmentation-labeled source for the
other distress types is added.

## Requires ArcGIS Pro

`arcgis.learn` only runs inside ArcGIS Pro's Python environment or a clone
of it — it is not pip-installable standalone. One-time setup (same as
Phase 1's notebook runner):

1. Package Manager → Environment Manager → clone the default environment
2. With the clone active: `pip install nbclient nbformat ipykernel` (for
   the headless notebook runner)
3. Register the clone as a Jupyter kernel:
   `python -m ipykernel install --user --name python3`
4. Launch from Pro's Python Command Prompt with that cloned environment active

Outside ArcGIS Pro, every script here still runs — it detects the missing
`arcgis` import, validates that the Phase 1 dataset (and, for evaluation,
the trained models) actually exist, and tells you what to do instead of
crashing. That behavior is what's been tested in this repo's dev sandbox
(no GPU/ArcGIS available there).

Live-in-ArcGIS-Pro status: **detection training has been confirmed
working** end to end (`SingleShotDetector` trained through
`average_precision_score()` and `save()`). **Segmentation training against
`segmentation_export/` has not yet been confirmed** — `06_export_segmentation_training_data.py`'s
individual pieces (Copy Raster, Build RAT, Set Raster Properties, the
export tool itself) were each verified interactively in ArcGIS Pro, but
the scripted batch version and `prepare_data()` reading its output are
still pending a real run.

## Layout

```
phase2_model_training/
├── training_config.py            # shared paths + hyperparameters (single source of truth)
├── 01_train_detection_model.py   # SingleShotDetector training + save
├── 02_train_segmentation_model.py # UnetClassifier training + save
├── 03_evaluate_models.py         # load saved models, report AP / mIoU on test split
├── 04_verify_dlpk.py             # confirm each model's .dlpk exists -- see "Deep Learning Package" below
├── Phase2_Model_Training.ipynb   # same 3 steps as one notebook
├── run_phase2_notebook.py        # headless notebook runner (nbclient/nbconvert)
├── _build_notebook.py            # regenerates the .ipynb from source -- edit this, not the JSON
└── requirements.txt
```

## Deep Learning Package (.dlpk) for ArcGIS Pro

No separate packaging step is needed to use these models natively in
ArcGIS Pro (e.g. with **"Detect Objects Using Deep Learning"** /
**"Classify Pixels Using Deep Learning"**, or to share/publish the model):
`model.save()` in `01_train_detection_model.py` / `02_train_segmentation_model.py`
already creates the Esri Model Definition (`.emd`) **and** the Deep
Learning Package (`.dlpk`) together, as one operation.

Run `python 04_verify_dlpk.py` after training to confirm each model's
`.dlpk` actually landed in `models/<model_name>/` — it reports the file
and its size if found, or tells you what to check if it's missing
(`save_inference_file` shouldn't be set to `False`; as a fallback, ArcGIS
Pro's **Share tab → Deep Learning** option can package an `.emd` into a
`.dlpk` manually).

## Running as standalone scripts

```bash
# from ArcGIS Pro's Python Command Prompt, cloned env active
python 01_train_detection_model.py
python 02_train_segmentation_model.py
python 03_evaluate_models.py
```

By default all three look for Phase 1's output at
`../phase1_dataset_prep/unified_data`. Override with `--data-dir PATH` if
it lives elsewhere. `--epochs N` overrides the default epoch count on the
two training scripts.

## Running as a notebook

Open `Phase2_Model_Training.ipynb`, edit `DATA_DIR` in the bootstrap cell if
needed, and run top to bottom. To run it headlessly:

```bash
python run_phase2_notebook.py --data-dir "G:\path\to\phase1_dataset_prep\unified_data"
```

Writes `Phase2_Model_Training_executed.ipynb` with all outputs filled in;
if a cell errors, the partial notebook is still saved so you can inspect
the traceback.

## Output

```
models/
├── ssd_crack_detector/        # SingleShotDetector .emd + weights
└── unet_crack_segmenter/      # UnetClassifier .emd + weights
logs/
├── detection_metrics.json     # per-class average precision
├── segmentation_metrics.json  # per-class mean IoU
└── evaluation_report.json     # both, consolidated (from 03_evaluate_models.py)
```

`models/` and `logs/` are gitignored — they're run artifacts, not source.

## What's next (not yet implemented)

Phase 3 (condition ranking + distress-type classification derived from
these models' outputs) and Phase 4 (GIS survey-data integration) are not
part of this folder yet.
