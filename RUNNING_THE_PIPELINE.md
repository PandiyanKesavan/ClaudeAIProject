# Running the Full Pipeline for Real

Everything under `phase1_dataset_prep/`, `phase2_model_training/`,
`phase3_condition_assessment/`, and `phase4_gis_integration/` was built and
validated using synthetic data and dry runs (see each folder's README for
exactly what was tested and how). This guide is the other half: how to
actually run it against real data and get real results. It assumes you're
starting from nothing but a clone of this repo.

Phases 2-4's ArcGIS-dependent steps have **not** been executed against a
real ArcGIS Pro install — only validated for syntax and control flow. Budget
time to debug field names / API signatures the first time you run each one
for real; the scripts print clear errors and save partial notebook output
when something fails, rather than failing silently.

---

## 0. Prerequisites

- **ArcGIS Pro** (licensed install), version that supports `arcgis.learn`
  (2.6+; check your version's compatible `arcgis` Python API release).
- ArcGIS Pro's **Deep Learning Libraries** installed — in ArcGIS Pro, or
  via the standalone installer from Esri's downloads page for your Pro
  version. Without this, `import arcgis.learn` fails even inside Pro's own
  environment.
- A GPU is strongly recommended for Phase 2 (training). CPU training will
  run but is impractically slow for anything beyond a handful of epochs.
- Enough disk space for RDD2022 + the Roboflow dataset (a few GB) plus
  model checkpoints (Phase 2 can produce multi-hundred-MB `.dlpk` files
  per model).

## 1. One-time ArcGIS Pro environment setup

`arcgis.learn` and `arcpy` both need to run from ArcGIS Pro's Python
environment. Its default `arcgispro-py3` environment is **read-only**, so
clone it once:

1. ArcGIS Pro → **Package Manager** → **Environment Manager** → clone the
   default environment (gives you a writable copy, e.g. `arcgispro-py3-clone`).
2. Activate the clone, then install the extra packages this repo's scripts
   need for headless notebook execution:
   ```
   pip install nbclient nbformat ipykernel
   python -m ipykernel install --user --name python3
   ```
3. From now on, **always** launch a Python Command Prompt from ArcGIS Pro
   with that cloned environment active before running any Phase 2-4 script
   or notebook. (Start Menu → "Python Command Prompt" shortcut ArcGIS Pro
   installs, or `activate arcgispro-py3-clone` from an ArcGIS-aware shell.)
4. Sanity check:
   ```
   python -c "import arcgis.learn; import arcpy; print('OK')"
   ```
   If this fails, fix it before going any further — nothing in Phases 2-4
   will work without both imports succeeding.

## 2. Get the code

```bash
git clone <this-repo-url>
cd ClaudeAIProject
git checkout claude/session-be7cfe1a-jjbhus   # or main, once merged
```

## 3. Phase 1 — Dataset Preparation

Runs in **any** Python (does not require ArcGIS Pro, except its optional
Step 5 databunch build).

```bash
cd phase1_dataset_prep
pip install -r requirements.txt
python 01_setup_directories.py
```

Now populate the folders the last command just created:

- **RDD2022** (CC BY-SA 4.0): download from the official RDD2022 release
  (search "RDD2022 Road Damage Dataset" — hosted on GitHub/Zenodo by the
  dataset authors) and extract so you have:
  ```
  raw_data/rdd2022/JPEGImages/*.jpg
  raw_data/rdd2022/Annotations/*.xml
  ```
- **Roboflow Crack Segmentation Dataset**: from Roboflow Universe, export
  in **YOLOv8 segmentation** format, and extract so you have:
  ```
  raw_data/roboflow_crack_seg/data.yaml
  raw_data/roboflow_crack_seg/train/images/, train/labels/
  raw_data/roboflow_crack_seg/valid/images/, valid/labels/
  raw_data/roboflow_crack_seg/test/images/,  test/labels/
  ```
  Check that dataset's license tag on its Roboflow page before use.

Then run the conversion pipeline:

```bash
python 02_convert_rdd2022.py
python 03_convert_roboflow_seg.py
python 04_split_and_audit.py
python 05_prepare_arcgis_data.py   # requires ArcGIS Pro's environment for the databunch build; still works without it
```

(`05_prepare_arcgis_data.py`'s segmentation databunch check needs Step 6, below,
to have already run — if run first, it still succeeds for detection and just
reports the segmentation export is missing.)

Check the results before moving on:

```bash
cat unified_data/dataset_audit.csv     # per-class instance counts -- make sure no class is empty
```

If a class has zero instances, your source dataset extraction or label
mapping (`taxonomy_config.py`) needs a look before Phase 2 will be able to
learn that class at all.

**Required before Phase 2 segmentation training** — `arcgis.learn`'s
`prepare_data(dataset_type="Classified_Tiles")` needs ArcGIS Pro's own
"Export Training Data For Deep Learning" export format, not Phase 1's raw
`unified_data/segmentation/images/+labels/` PNGs. Run, in ArcGIS Pro's
Python environment, starting with a small `--limit` to sanity check the
output before running the whole dataset (can use noticeably more disk
space than the source images — one 256x256 test image produced 16 tiles):

```bash
python 06_export_segmentation_training_data.py --limit 2
# inspect unified_data/segmentation_export/, then run the full dataset:
python 06_export_segmentation_training_data.py
```

See `phase1_dataset_prep/README.md`'s "Step 6" section for why this is
needed and what it does under the hood (classified-raster conversion +
the real ArcGIS export tool).

Equivalent notebook: open `Phase1_Dataset_Preparation.ipynb` in ArcGIS
Pro's Notebook pane or Jupyter, edit `BASE`, run top to bottom. Headless:
`python run_phase1_notebook.py --base-dir "<path>"`.

## 4. Phase 2 — Model Training

**Requires the ArcGIS Pro environment from Step 1.**

```bash
cd ../phase2_model_training
python 01_train_detection_model.py --epochs 25
python 02_train_segmentation_model.py --epochs 40
python 03_evaluate_models.py
```

- Defaults read Phase 1's output from `../phase1_dataset_prep/unified_data`
  — override with `--data-dir` if you moved it.
- Expect training to take from tens of minutes to several hours per model
  depending on dataset size, `--epochs`, and GPU.
- Watch the printed `lr_find()` suggestion and per-epoch loss; if loss
  plateaus early or diverges, adjust `training_config.py`'s
  `epochs`/`backbone` and re-run.
- Check results:
  ```bash
  cat logs/detection_metrics.json      # per-class average precision
  cat logs/segmentation_metrics.json   # per-class mean IoU
  cat logs/evaluation_report.json      # both, consolidated (from 03)
  ```
  Low AP/IoU on a specific class usually means too few training instances
  of that class — check back against Phase 1's `dataset_audit.csv`.

Equivalent notebook: `Phase2_Model_Training.ipynb`, or headless via
`python run_phase2_notebook.py --data-dir "<path>"`.

Output models land in `models/ssd_crack_detector/` and
`models/unet_crack_segmenter/` (`.emd` + weights) — Phase 3 needs these.

## 5. Phase 3 — Condition Ranking & Distress-Type Classification

**Step 1 requires ArcGIS Pro's environment; Step 2 does not.**

Pick a folder of road images to assess — this can be Phase 1's held-out
test split (`../phase1_dataset_prep/unified_data/detection/images`,
filtered to `test.txt`) or a completely new folder of field-collected
photos.

```bash
cd ../phase3_condition_assessment
pip install -r requirements.txt   # only needed for Step 2's deps outside ArcGIS Pro

python 01_run_inference.py --images-dir /path/to/images
python 02_condition_ranking.py
```

Check results:

```bash
cat reports/distress_report.csv    # one row per image: score, category, distress types
```

Spot-check a handful of images against their score by eye — does a photo
you'd call "bad" actually score low? If the ranking "feels" wrong across
many images, revisit `severity_config.py`'s `SEVERITY_WEIGHTS` (it's an
explicitly uncalibrated heuristic — see that file's docstring and Phase
3's README) before trusting the scores for anything downstream.

Equivalent notebook: `Phase3_Condition_Assessment.ipynb`, or headless via
`python run_phase3_notebook.py --images-dir "<path>"`.

## 6. Phase 4 — GIS Integration

**Steps 1 and 3 require ArcGIS Pro's environment; Step 2 does not.**

You need two additional real-world inputs this repo doesn't provide:

- **`image_locations.csv`** — columns `image_name, lat, lon` (WGS84), one
  row per image you ran Phase 3 inference on. If your images have GPS
  EXIF tags, extract them yourself (e.g. with `Pillow`'s `ExifTags`) into
  this format; this repo's Phase 4 only consumes the CSV, it doesn't
  extract EXIF.
- **A road segment feature class or shapefile** — your agency's road
  network, with a unique ID field per segment (default expected name:
  `segment_id`; pass `--segment-id-field` if yours differs).

```bash
cd ../phase4_gis_integration

python 01_join_images_to_segments.py \
    --image-locations image_locations.csv \
    --road-network /path/to/road_segments.shp \
    --max-distance 50

python 02_aggregate_segment_scores.py \
    --all-segment-ids /path/to/all_segment_ids.csv   # optional, see below

python 03_export_gis_layer.py --road-network /path/to/road_segments.shp
```

- `--all-segment-ids` is an optional CSV with just a `segment_id` column
  covering *every* segment in your network (export it from your road
  network's attribute table). Without it, segments with zero surveyed
  images simply won't appear in the summary; with it, they show up
  explicitly as `"No Data"`.
- Check results:
  ```bash
  cat outputs/network_summary.json          # network-wide rollup
  head outputs/segment_condition_summary.csv
  ```
- Load `outputs/road_network_condition.shp` into ArcGIS Pro to see the
  condition-attributed network on a map — symbolize by
  `condition_category` for a quick visual gut-check that it matches what
  you'd expect from local knowledge of the network.

Equivalent notebook: `Phase4_GIS_Integration.ipynb`, or headless via
`python run_phase4_notebook.py --image-locations "<path>" --road-network "<path>"`.

---

## If something fails

Every ArcGIS-dependent script/notebook cell in this repo checks for
`arcgis`/`arcpy` availability and required inputs before doing real work,
and prints what's missing rather than crashing with a bare traceback —
read that message first. If it's an actual `arcpy`/`arcgis.learn` API
error (wrong field name, unsupported `dataset_type`, etc.), that's exactly
the kind of thing that couldn't be caught without a real ArcGIS Pro
install (see each phase's README for what was and wasn't validated) — fix
it against your installed version's documentation and, if it's a
general/reusable fix (not specific to your data), it's worth folding back
into the script for next time.
