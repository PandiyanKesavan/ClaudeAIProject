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

## Known open items

- Phase 1's `05_prepare_arcgis_data.py` (and its notebook Step 5) use
  `dataset_type="RCNN_Masks"` for the segmentation databunch, but Phase 1's
  mask format (pixel value = class index) is actually arcgis.learn's
  `"Classified_Tiles"` format — Phase 2 onward already use the correct
  value. Not fixed in Phase 1 itself yet.
