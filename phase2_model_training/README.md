# Phase 2 — Model Training

Trains the two models Phase 1's unified dataset was built for:

- **Detection** — `SingleShotDetector` (arcgis.learn), trained on
  `unified_data/detection/` (PASCAL VOC bounding boxes)
- **Segmentation** — `UnetClassifier` (arcgis.learn), trained on
  `unified_data/segmentation/` (class-index PNG masks)

Both consume Phase 1's `unified_data/` output directly and share its
taxonomy (`background`, `longitudinal_crack`, `transverse_crack`,
`alligator_crack`, `block_crack`, `pothole`, `raveling`, `rutting`,
`patching`). Condition ranking (pavement scoring) and distress-type
reporting are downstream of these models and not part of this phase.

## Important: dataset_type and folder naming for segmentation

Phase 1's `unified_data/segmentation/labels/` are single-channel PNGs where
each pixel value **is** the class index — i.e. arcgis.learn's
`"Classified_Tiles"` format for pixel classification (`UnetClassifier`,
`PSPNetClassifier`, `DeepLab`), **not** `"RCNN_Masks"` (which expects one
binary mask per object instance, for Mask R-CNN instance segmentation).
`training_config.py` uses `"Classified_Tiles"`.

That folder must also be named exactly `labels` (not `masks`) — confirmed by
a live `UnboundLocalError` inside `arcgis.learn`'s own `prepare_data()`
source when it was named `masks`: for `"Classified_Tiles"`, it hardcodes
`x.parents[1] / "labels"` when looking for the label-raster folder sibling
to `images/`, with no way to override the name. Phase 1's conversion scripts
and this phase's training scripts both write/read `labels/`.

Phase 1's `05_prepare_arcgis_data.py` and notebook Step 5 originally used
`dataset_type="RCNN_Masks"` for the same mask format, which would have
errored against real data inside ArcGIS Pro — this has since been fixed to
`"Classified_Tiles"` there too, so Phase 1 and Phase 2 are now consistent.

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
(no GPU/ArcGIS available there); the actual `arcgis.learn` training calls
are untested outside ArcGIS Pro.

## Layout

```
phase2_model_training/
├── training_config.py            # shared paths + hyperparameters (single source of truth)
├── 01_train_detection_model.py   # SingleShotDetector training + save
├── 02_train_segmentation_model.py # UnetClassifier training + save
├── 03_evaluate_models.py         # load saved models, report AP / mIoU on test split
├── Phase2_Model_Training.ipynb   # same 3 steps as one notebook
├── run_phase2_notebook.py        # headless notebook runner (nbclient/nbconvert)
├── _build_notebook.py            # regenerates the .ipynb from source -- edit this, not the JSON
└── requirements.txt
```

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
