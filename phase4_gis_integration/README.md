# Phase 4 — GIS Integration

Maps Phase 3's per-image condition scores onto road segment geometry and
rolls them up into network-level condition summaries — the step that turns
"this photo scored 62" into "this road segment, and the network as a
whole, is in this condition."

## Pipeline

1. **`01_join_images_to_segments.py`** (arcpy, ArcGIS Pro only) — given a
   CSV of `image_name, lat, lon` and a road segment feature class, finds
   the nearest segment to each image (`arcpy.analysis.GenerateNearTable`)
   and writes `outputs/image_segment_join.csv`. Images farther than
   `--max-distance` (default 50m) from any segment are left unmatched
   rather than force-assigned.
2. **`02_aggregate_segment_scores.py`** (pure Python, no arcpy) — combines
   Phase 3's `distress_report.csv` with Step 1's join to produce
   `outputs/segment_condition_summary.csv` (one row per segment: image
   count, mean/min score, condition category, dominant distress types) and
   `outputs/network_summary.json` (network-wide rollup: overall mean
   score, condition-category distribution, unmatched/unscored counts).
3. **`03_export_gis_layer.py`** (arcpy, ArcGIS Pro only) — joins Step 2's
   summary onto the road network's actual geometry and exports a new
   feature class/shapefile, ready to load into ArcGIS Pro or publish as a
   web map layer.

## Requires ArcGIS Pro for Steps 1 and 3

`arcpy` is ArcGIS Pro's native geoprocessing API and is **not
pip-installable** outside it (unlike `arcgis.learn`, which can at least be
attempted via conda). Steps 1 and 3 only run inside ArcGIS Pro's Python
environment (or a licensed clone of it) and were written against the
documented `arcpy` API but **not executed against a real ArcGIS Pro
install or geodatabase** — verify field names and exact behavior
(`GenerateNearTable`, `XYTableToPoint`, `JoinField`) against your ArcGIS
Pro version before relying on this in production.

**Step 2 has no ArcGIS dependency** and was fully executed and verified in
this repo's dev sandbox (both as the standalone script and via a full
headless notebook run), against synthetic join data — see "Testing Step 2"
below.

## Layout

```
phase4_gis_integration/
├── gis_config.py                  # shared paths + settings (segment id field, join distance)
├── 01_join_images_to_segments.py  # arcpy: image locations -> nearest segment
├── 02_aggregate_segment_scores.py # pure Python: per-segment + network condition summaries
├── 03_export_gis_layer.py         # arcpy: attach summary to road network geometry, export
├── Phase4_GIS_Integration.ipynb   # same 3 steps as one notebook
├── run_phase4_notebook.py         # headless notebook runner (nbclient/nbconvert)
├── _build_notebook.py             # regenerates the .ipynb from source -- edit this, not the JSON
├── tools/generate_synthetic_gis_data.py  # fake join data to test Step 2 without arcpy
└── requirements.txt
```

## Running as standalone scripts

```bash
pip install -r requirements.txt

# Steps 1 and 3 require ArcGIS Pro's Python environment
python 01_join_images_to_segments.py \
    --image-locations image_locations.csv \
    --road-network path/to/road_segments.shp

# Step 2 runs anywhere:
python 02_aggregate_segment_scores.py \
    --distress-report ../phase3_condition_assessment/reports/distress_report.csv \
    --segment-join outputs/image_segment_join.csv \
    --all-segment-ids outputs/all_segment_ids.csv   # optional, includes zero-image segments

python 03_export_gis_layer.py --road-network path/to/road_segments.shp
```

`image_locations.csv` needs columns `image_name, lat, lon` (WGS84). The
road network feature class needs a unique segment ID field (default
`segment_id`; override everywhere with `--segment-id-field`).

### Testing Step 2 without arcpy

```bash
# from phase3_condition_assessment/: produce a distress_report.csv to feed this phase
python ../phase3_condition_assessment/tools/generate_synthetic_predictions.py \
    --out-dir ../phase3_condition_assessment/predictions
python ../phase3_condition_assessment/02_condition_ranking.py

# from phase4_gis_integration/: stand in for Step 1's output, then run Step 2 for real
python tools/generate_synthetic_gis_data.py
python 02_aggregate_segment_scores.py --all-segment-ids outputs/all_segment_ids.csv
```

The synthetic data reuses Phase 3's `clean`/`light`/`moderate`/`severe`
scenario images, spread across 3 segments with different mixes (plus 2
zero-image segments to exercise "No Data"). Verified result: `SEG-001`
(clean + clean + light) → 98.17 / Good, `SEG-002` (light + moderate) →
78.54 / Satisfactory, `SEG-003` (moderate + severe + severe) → 20.86 /
Failed — condition degrades exactly as the underlying images would
suggest, and the two empty segments correctly show up as `No Data` rather
than being silently dropped.

## Running as a notebook

Open `Phase4_GIS_Integration.ipynb`, edit `IMAGE_LOCATIONS_CSV` /
`ROAD_NETWORK_FC` in Step 1's cell for real inference, and run top to
bottom — Step 2 still works if Steps 1/3 are skipped, as long as
`outputs/image_segment_join.csv` exists already (real or synthetic).
Headless:

```bash
python run_phase4_notebook.py --image-locations image_locations.csv --road-network path/to/road_segments.shp
```

This notebook was executed headlessly end-to-end in this repo's dev
sandbox (Steps 1/3 gracefully skipped, no arcpy; Step 2 ran for real
against synthetic data) and produced no errors.

## Output

```
outputs/
├── image_segment_join.csv          # from Step 1 (or the synthetic generator)
├── segment_condition_summary.csv   # from Step 2: per-segment rollup
├── network_summary.json            # from Step 2: network-wide rollup
└── road_network_condition.shp      # from Step 3: geometry + condition attributes
```

`outputs/` is gitignored — it's run artifacts, not source.

## Known open items from earlier phases

- Phase 1's `05_prepare_arcgis_data.py` (and its notebook Step 5) use
  `dataset_type="RCNN_Masks"` for the segmentation databunch, but Phase
  1's mask format (pixel value = class index) is actually arcgis.learn's
  `"Classified_Tiles"` format — Phase 2 already uses the correct value.
  Not fixed in Phase 1 yet; flag if you want it changed there too.
