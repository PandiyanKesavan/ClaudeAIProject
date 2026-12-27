# Phase 1 — Dataset Acquisition & Preparation

Part of a GeoAI road-crack detection project: detect pavement distress
(cracks, potholes, raveling, etc.), rank pavement condition, and classify
distress type, by combining computer vision with geospatial (ArcGIS)
tooling. Phase 1 covers only dataset preparation — unifying multiple public
crack-detection datasets into one taxonomy and one training-ready layout.

## What this does

Combines two source datasets, each with their own label vocabulary, into a
single unified distress taxonomy and two training-ready formats:

- **RDD2022** (PASCAL VOC bounding boxes) → object detection training set
- **Roboflow "Crack Segmentation Dataset"** (YOLO polygon segmentation) →
  semantic segmentation training set (PNG masks)

Both get mapped onto the same `UNIFIED_CLASSES` list in `taxonomy_config.py`,
split into stratified train/val/test sets, and audited for class balance.

## Unified taxonomy

```
background, longitudinal_crack, transverse_crack, alligator_crack,
block_crack, pothole, raveling, rutting, patching
```

Per-dataset label mappings (`RDD_LABEL_MAP`, `ROBOFLOW_SEG_LABEL_MAP`) live
in `taxonomy_config.py`. A dataset label mapped to `None` is dropped during
conversion (e.g. RDD2022's `D43`/`D44`, which are line/crosswalk-blur
codes, not pavement distress).

## Layout

```
phase1_dataset_prep/
├── taxonomy_config.py            # unified taxonomy + label maps (single source of truth)
├── 01_setup_directories.py       # create raw_data/, unified_data/, logs/
├── 02_convert_rdd2022.py         # PASCAL VOC -> unified taxonomy (detection)
├── 03_convert_roboflow_seg.py    # YOLO polygons -> unified taxonomy PNG masks (segmentation)
├── 04_split_and_audit.py         # stratified train/val/test split + class balance CSV
├── 05_prepare_arcgis_data.py     # arcgis.learn prepare_data databunches (ArcGIS Pro only)
├── 06_export_segmentation_training_data.py  # real ArcGIS export for segmentation training (ArcGIS Pro only)
├── Phase1_Dataset_Preparation.ipynb   # steps 1-6 as one notebook
├── run_phase1_notebook.py        # headless notebook runner (nbclient/nbconvert)
├── _build_notebook.py            # regenerates the .ipynb from source -- edit this, not the JSON
├── tools/generate_synthetic_data.py  # fake RDD2022 + Roboflow data for testing the pipeline
└── requirements.txt
```

## Running as standalone scripts

```bash
pip install -r requirements.txt

python 01_setup_directories.py
# extract RDD2022 into raw_data/rdd2022/ (JPEGImages/ + Annotations/)
# extract the Roboflow export into raw_data/roboflow_crack_seg/ (data.yaml + train/valid/test)
python 02_convert_rdd2022.py
python 03_convert_roboflow_seg.py
python 04_split_and_audit.py
python 06_export_segmentation_training_data.py --limit 2   # ArcGIS Pro only -- see below, test with --limit first
# once the full export (no --limit) looks good:
python 05_prepare_arcgis_data.py   # full databunch build requires ArcGIS Pro's `arcgis` package
```

Step 5's segmentation databunch check needs Step 6's output to already exist — if
run before Step 6, it still succeeds for detection and just reports that the
segmentation export is missing.

Every script accepts `--base PATH` to target a project folder other than
its own directory (default).

## Important: Step 6 is required before Phase 2 segmentation training

`05_prepare_arcgis_data.py`'s own databunch build and Phase 2's segmentation
training both call `arcgis.learn.prepare_data(dataset_type="Classified_Tiles")`,
which does **not** just want the `unified_data/segmentation/images/+labels/`
PNG pair Step 3 produces — confirmed via a live `UnboundLocalError` inside
`arcgis.learn`'s own source (`get_y_func(x, ext=right)`, with `right` never
assigned). It expects the actual output of ArcGIS Pro's **"Export Training
Data For Deep Learning"** tool: image/label chips plus
`esri_accumulated_stats.json` and an `.emd` file.

`06_export_segmentation_training_data.py` automates that: for every
image/label pair, it converts the label PNG into a proper classified raster
(`Copy Raster` → `Build Raster Attribute Table` → `Set Raster Properties`
with `Data Type = Thematic` — needed to clear ArcGIS's **"Error 002090:
Raster is not thematic"**, confirmed interactively in ArcGIS Pro), then runs
`arcpy.ia.ExportTrainingDataForDeepLearning` (confirmed working with 256×256
tiles, 128×128 stride, TIFF chips), accumulating every image's chips into one
combined `unified_data/segmentation_export/` folder.

Requires ArcGIS Pro's Python environment (arcpy + Image Analyst extension).
**Start with `--limit 2` or `--limit 3`** to confirm the output looks right
before running it over the whole dataset — each image can produce multiple
tiles (confirmed: one 256×256 image produced 16 tiles at 128 stride), so a
full run can use meaningfully more disk space than the source images did.

The label raster's `nodata_value` is explicitly set to `255` (outside the
unified taxonomy's real 0-8 value range) during the PNG→TIFF conversion —
without this, ArcGIS treats pixel value 0 as a reserved "NoData" marker on
single-band rasters by default, which showed up live as segmentation class
0 reporting as `'NoData'` instead of `'background'` even with Phase 2's
`class_mapping` passed. **If you exported before this fix, delete
`unified_data/segmentation_export/` and re-run Step 6** — rasters exported
before it have the old (incorrect) NoData assignment baked in and won't
self-correct by re-running anything downstream.

This step is also available as **Step 6** in `Phase1_Dataset_Preparation.ipynb`
(after Step 5) — it defaults to `EXPORT_LIMIT = 2` so you can confirm the
output before processing everything; set `EXPORT_LIMIT = None` and re-run
the cell for the full dataset, then re-run **Step 5's** cell to confirm the
segmentation databunch now builds.

## Running as a notebook

Open `Phase1_Dataset_Preparation.ipynb` in Jupyter or ArcGIS Pro's Notebook
pane, edit the `BASE` path in the bootstrap cell, and run top to bottom. The
taxonomy cell uses `%%writefile taxonomy_config.py` to write the module to
disk in `BASE` before importing it, so the import works even though this is
a notebook rather than a package.

To regenerate the notebook after editing its content, edit `_build_notebook.py`
and re-run it — don't hand-edit the `.ipynb` JSON directly.

### Running the notebook headlessly (e.g. from ArcGIS Pro)

ArcGIS Pro's default `arcgispro-py3` environment is read-only. One-time setup:

1. Package Manager → Environment Manager → clone the default environment
2. With the clone active: `pip install nbclient nbformat ipykernel`
3. Register the clone as a Jupyter kernel: `python -m ipykernel install --user --name python3`
4. Launch from Pro's Python Command Prompt with that cloned environment active

Then:

```bash
python run_phase1_notebook.py --base-dir "G:\path\to\your\project"
```

This executes every cell via `nbclient` (falls back to `nbconvert` if
unavailable) and writes `Phase1_Dataset_Preparation_executed.ipynb` with all
outputs filled in. If a cell errors, the partial notebook is still saved so
you can inspect the traceback inside the failing cell.

## Testing the pipeline without the real datasets

`tools/generate_synthetic_data.py` writes small fake RDD2022 (VOC XML) and
Roboflow (YOLO segmentation) datasets, enough to exercise every conversion,
split, and audit step end to end:

```bash
python 01_setup_directories.py
python tools/generate_synthetic_data.py --n-rdd 18 --n-roboflow 18
python 02_convert_rdd2022.py
python 03_convert_roboflow_seg.py
python 04_split_and_audit.py
python 06_export_segmentation_training_data.py --limit 2   # ArcGIS Pro only
python 05_prepare_arcgis_data.py
```

This is for validating the pipeline logic only — the synthetic images are
random noise, not usable for training a real model. `06_export_segmentation_training_data.py`'s
dataset-existence checks were validated this way (outside ArcGIS Pro, it
correctly reports "arcpy not found" once given real images/labels to find);
the actual `arcpy`/`arcgis.ia` export calls were confirmed working
interactively in ArcGIS Pro, not via this synthetic-data path.

## Output

```
unified_data/
├── detection/{images,labels}/     # unified-taxonomy VOC XML + matching JPGs
├── detection/{train,val,test}.txt # stratified split (by dominant class per sample)
├── segmentation/{images,labels}/  # unified-taxonomy PNG masks + matching images
│                                 #   (intermediate input to Step 6, NOT what Phase 2 trains from)
├── segmentation/{train,val,test}.txt
├── segmentation_export/           # from Step 6 -- the real ArcGIS export Phase 2 actually trains from
├── dataset_audit.csv              # per-class instance counts, detection + segmentation
└── class_map.json                 # UNIFIED_CLASSES, for downstream training scripts
```

## Licensing

- RDD2022: CC BY-SA 4.0 — attribution required for redistribution/derivatives.
- Roboflow "Crack Segmentation Dataset": license varies by uploader on
  Roboflow Universe — check the specific dataset page before use.

See `DATASET_LICENSES` in `taxonomy_config.py`.

## What's next (not yet implemented)

Phase 1 only prepares data. Later phases (model training for detection and
segmentation, pavement condition ranking, distress-type classification, and
GIS survey-data integration) are not part of this folder yet.
