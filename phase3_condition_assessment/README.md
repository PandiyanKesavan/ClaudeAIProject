# Phase 3 — Condition Ranking & Distress-Type Classification

Turns Phase 2's trained detector + segmenter into something usable: run
them over a folder of road images, then combine both models' predictions
per image into a distress-type summary and a 0-100 condition score.

- **Distress-type classification** — for each image, which unified-taxonomy
  classes are present (from either model), with instance counts and
  affected-area fraction per class.
- **Condition ranking** — those per-class stats combined into a single
  0-100 `condition_score` and a `condition_category` label (`Good` /
  `Satisfactory` / `Fair` / `Poor` / `Very Poor` / `Failed`).

Unlike Phases 1-2, **Step 2 here has no ArcGIS dependency** — it's pure
Python and runs anywhere, including in a plain CI/dev environment, as long
as it has prediction data to read (real, from Step 1, or synthetic, from
`tools/generate_synthetic_predictions.py`).

## Important: this is a heuristic, not a pavement-engineering standard

`severity_config.py`'s `SEVERITY_WEIGHTS` and the deduction formula in
`02_condition_ranking.py` are a starting point for *relative* ordering
(worse images score lower) — they are **not** calibrated to ASTM D6433 PCI
or any specific agency's rating manual. Before using scores for real
maintenance-prioritization decisions, recalibrate the weights against your
own agency's condition ratings once you have ground truth to compare
against.

The formula, per class present in an image:

```
raw_deduction   = weight * (COUNT_FACTOR * instance_count + AREA_FACTOR * area_fraction)
deduction       = min(raw_deduction, weight * DEDUCTION_CAP_MULTIPLIER)
total_deduction = min(sum(deduction for all classes present), 100)
condition_score = 100 - total_deduction
```

`area_fraction` is the max of the detection-bbox-area fraction and the
segmentation-pixel-area fraction for that class, so a class caught by
either model counts.

## Layout

```
phase3_condition_assessment/
├── severity_config.py               # severity weights + condition-score bands (single source of truth)
├── 01_run_inference.py              # run Phase 2 models on an image folder -> predictions/
├── 02_condition_ranking.py          # predictions/ -> distress-type + condition-score report (no arcgis needed)
├── Phase3_Condition_Assessment.ipynb # same 2 steps as one notebook
├── run_phase3_notebook.py           # headless notebook runner (nbclient/nbconvert)
├── _build_notebook.py               # regenerates the .ipynb from source -- edit this, not the JSON
├── tools/generate_synthetic_predictions.py  # fake predictions to test Step 2 without a trained model
└── requirements.txt
```

## Running as standalone scripts

```bash
pip install -r requirements.txt

# Step 1 requires ArcGIS Pro's Python environment (arcgis.learn) and
# trained models from phase2_model_training/
python 01_run_inference.py --images-dir /path/to/road/images

# Step 2 runs anywhere, using Step 1's output by default:
python 02_condition_ranking.py
```

Both scripts accept `--predictions-dir` / `--out-dir` / `--models-dir` to
point at non-default locations; see `--help` on each.

### Testing Step 2 without ArcGIS or a trained model

```bash
python tools/generate_synthetic_predictions.py
python 02_condition_ranking.py
```

Generates four scenarios (`clean`, `light`, `moderate`, `severe`) spanning
the condition spectrum, so you can see the scoring behave sensibly
end-to-end: `clean` → 100/Good, `severe` → 0/Failed, monotonically
decreasing in between. This was run in this repo's dev sandbox (no
ArcGIS/GPU there) to validate the scoring logic; Step 1's actual
`arcgis.learn` inference calls are untested outside ArcGIS Pro.

## Running as a notebook

Open `Phase3_Condition_Assessment.ipynb`, edit `IMAGES_DIR` in Step 1's
cell if you want real inference, and run top to bottom — Step 2 works even
if Step 1 is skipped, as long as `predictions/` has something in it
already (real or synthetic). Headless:

```bash
python run_phase3_notebook.py --images-dir /path/to/road/images
```

Writes `Phase3_Condition_Assessment_executed.ipynb` with all outputs
filled in. This notebook was executed headlessly end-to-end in this repo's
dev sandbox against synthetic predictions and produced no errors.

## Output

```
predictions/
├── detections.json            # from Step 1 (or the synthetic generator)
└── segmentation_masks/*.png
reports/
├── distress_report.json       # full per-image detail: score, category, per-class breakdown
└── distress_report.csv        # one row per image: score, category, distress types present
```

`predictions/` and `reports/` are gitignored — they're run artifacts, not source.

## What's next (not yet implemented)

Phase 4 (GIS integration: mapping per-image scores/distress onto road
segment geometry, aggregating to network-level condition summaries) is not
part of this folder yet.
