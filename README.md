# ClaudeAIProject — GeoAI Road Crack Detection

A GeoAI approach to pavement distress assessment: detecting crack types,
ranking pavement condition, and classifying distress by combining computer
vision (detection/segmentation models) with geospatial (ArcGIS) tooling.

## Status

- [x] **Phase 1 — Dataset Acquisition & Preparation** (`phase1_dataset_prep/`):
  unifies RDD2022 and Roboflow's Crack Segmentation Dataset into one
  distress taxonomy, builds detection + segmentation training sets, splits
  and audits them. See `phase1_dataset_prep/README.md`.
- [ ] Phase 2+ (model training, condition ranking, distress classification,
  GIS survey integration): not yet implemented.
