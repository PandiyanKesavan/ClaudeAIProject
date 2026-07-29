# ClaudeAIProject — GeoAI Road Crack Detection

A GeoAI approach to pavement distress assessment: detecting crack types,
ranking pavement condition, and classifying distress by combining computer
vision (detection/segmentation models) with geospatial (ArcGIS) tooling.

## Status

- [x] **Phase 1 — Dataset Acquisition & Preparation** (`phase1_dataset_prep/`):
  unifies RDD2022 and Roboflow's Crack Segmentation Dataset into one
  distress taxonomy, builds detection + segmentation training sets, splits
  and audits them. See `phase1_dataset_prep/README.md`.
- [x] **Phase 2 — Model Training** (`phase2_model_training/`): trains a
  crack/distress object detector (SingleShotDetector) and a pixel
  classification segmenter (UnetClassifier) on Phase 1's unified dataset via
  arcgis.learn. Requires ArcGIS Pro. See `phase2_model_training/README.md`.
- [x] **Phase 3 — Condition Ranking & Distress-Type Classification**
  (`phase3_condition_assessment/`): runs the Phase 2 models over an image
  folder, then combines both models' predictions per image into a
  distress-type summary and a 0-100 condition score (heuristic, not a
  calibrated PCI standard). Scoring logic has no ArcGIS dependency. See
  `phase3_condition_assessment/README.md`.
- [x] **Phase 4 — GIS Integration** (`phase4_gis_integration/`): joins
  Phase 3's per-image condition scores onto road segment geometry (arcpy,
  ArcGIS Pro only) and rolls them up into per-segment and network-level
  condition summaries (pure Python, no ArcGIS dependency). See
  `phase4_gis_integration/README.md`.

## Pipeline

```
Phase 1              Phase 2                Phase 3                    Phase 4
dataset prep    ->    model training   ->    condition ranking    ->    GIS integration
(taxonomy +           (SingleShotDetector    (per-image distress-       (segment join +
 RDD2022/Roboflow      + UnetClassifier       type + condition           network-level
 conversion)           via arcgis.learn)       score via arcgis.learn    condition summary
                                                inference + pure          via arcpy + pure
                                                Python scoring)           Python aggregation)
```

## Running the pipeline for real

Each phase's README documents what was actually run and validated in this
repo's dev sandbox (mostly synthetic data + dry runs, since ArcGIS Pro
isn't available there). For the step-by-step guide to running all four
phases against real datasets, a real ArcGIS Pro environment, and your own
road network to get real results, see **[RUNNING_THE_PIPELINE.md](RUNNING_THE_PIPELINE.md)**.

## Known open items

- Everything that depends on `arcgis.learn` or `arcpy` (Phase 2 training,
  Phase 3 Step 1 inference, Phase 4 Steps 1 & 3) has been validated for
  syntax and control flow, but not executed against a real ArcGIS Pro
  install — that requires the actual ArcGIS Pro environment.
