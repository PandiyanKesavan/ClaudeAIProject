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
- [ ] Phase 4 (GIS survey-data integration): not yet implemented.
