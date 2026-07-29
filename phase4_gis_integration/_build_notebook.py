"""
One-off generator for Phase4_GIS_Integration.ipynb. Run this whenever the
notebook content needs to change, instead of hand-editing the .ipynb JSON.
"""
import json
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))


def code(src):
    cells.append(nbf.v4.new_code_cell(src))


md(
    """\
# Phase 4 -- GIS Integration

GeoAI Road Crack Detection project -- joins Phase 3's per-image condition
scores onto road segment geometry (Step 1), then rolls them up into
per-segment and network-level condition summaries (Step 2), and finally
exports an attribute-joined road network layer for mapping (Step 3).

Steps 1 and 3 require ArcGIS Pro's Python environment (arcpy). Step 2 is
pure Python and runs anywhere, including against the synthetic join data
from `tools/generate_synthetic_gis_data.py` if you just want to see the
report format without arcpy."""
)

code(
    """\
import os
import sys
import csv
import json
from pathlib import Path
from collections import defaultdict, Counter

print("Imports OK")"""
)

md("## Bootstrap")

code(
    """\
PHASE4_BASE = Path.cwd()
OUT_DIR = PHASE4_BASE / "outputs"
PHASE3_BASE = PHASE4_BASE.parent / "phase3_condition_assessment"
DISTRESS_REPORT = PHASE3_BASE / "reports" / "distress_report.csv"

SEGMENT_ID_FIELD = "segment_id"
MAX_JOIN_DISTANCE_METERS = 50.0

if str(PHASE3_BASE) not in sys.path:
    sys.path.insert(0, str(PHASE3_BASE))
from severity_config import condition_category

OUT_DIR.mkdir(parents=True, exist_ok=True)
print("OUT_DIR:", OUT_DIR)
print("DISTRESS_REPORT:", DISTRESS_REPORT)"""
)

md(
    """\
## Step 1 -- join images to road segments (ArcGIS Pro only)

Reads an `image_locations.csv` (image_name, lat, lon) and a road segment
feature class, and finds the nearest segment to each image via
`arcpy.analysis.GenerateNearTable`. Skips gracefully if `arcpy` isn't
available -- use `tools/generate_synthetic_gis_data.py` from a terminal to
populate `outputs/image_segment_join.csv` directly for testing Step 2."""
)

code(
    """\
# EDIT THESE PATHS to run Step 1 for real
IMAGE_LOCATIONS_CSV = PHASE4_BASE / "image_locations.csv"
ROAD_NETWORK_FC = r"path/to/road_segments.shp"

try:
    import arcpy
    ARCPY_AVAILABLE = True
except ImportError:
    ARCPY_AVAILABLE = False
    print("arcpy package not found in this environment -- switch to ArcGIS Pro's "
          "Python environment (with your cloned env active) to run this cell for real.")

if ARCPY_AVAILABLE and IMAGE_LOCATIONS_CSV.exists():
    scratch_gdb = arcpy.env.scratchGDB
    points_fc = str(Path(scratch_gdb) / "phase4_image_points")
    arcpy.management.XYTableToPoint(
        str(IMAGE_LOCATIONS_CSV), points_fc, "lon", "lat", coordinate_system=arcpy.SpatialReference(4326)
    )

    near_table = str(Path(scratch_gdb) / "phase4_image_near_segments")
    arcpy.analysis.GenerateNearTable(
        points_fc, ROAD_NETWORK_FC, near_table,
        closest="CLOSEST", closest_count=1, method="GEODESIC", distance_unit="Meters",
    )

    oid_field = arcpy.Describe(ROAD_NETWORK_FC).OIDFieldName
    segment_id_by_oid = {}
    with arcpy.da.SearchCursor(ROAD_NETWORK_FC, [oid_field, SEGMENT_ID_FIELD]) as cursor:
        for oid, seg_id in cursor:
            segment_id_by_oid[oid] = seg_id

    points_oid_field = arcpy.Describe(points_fc).OIDFieldName
    image_name_by_oid = {}
    with arcpy.da.SearchCursor(points_fc, [points_oid_field, "image_name"]) as cursor:
        for oid, image_name in cursor:
            image_name_by_oid[oid] = image_name

    join_rows = []
    with arcpy.da.SearchCursor(near_table, ["IN_FID", "NEAR_FID", "NEAR_DIST"]) as cursor:
        for in_fid, near_fid, near_dist in cursor:
            image_name = image_name_by_oid.get(in_fid)
            segment_id = segment_id_by_oid.get(near_fid)
            if image_name is None or segment_id is None:
                continue
            matched = near_dist <= MAX_JOIN_DISTANCE_METERS
            join_rows.append({
                "image_name": image_name,
                "segment_id": segment_id if matched else "",
                "distance_to_segment_m": round(near_dist, 2),
                "matched": matched,
            })

    join_path = OUT_DIR / "image_segment_join.csv"
    with open(join_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_name", "segment_id", "distance_to_segment_m", "matched"])
        writer.writeheader()
        writer.writerows(join_rows)
    print(f"wrote -> {join_path}")
else:
    print("Skipping Step 1 (arcpy unavailable or IMAGE_LOCATIONS_CSV missing). "
          "Run tools/generate_synthetic_gis_data.py from a terminal to populate "
          "outputs/image_segment_join.csv for testing Step 2.")"""
)

md("## Step 2 -- aggregate to segment + network condition summaries (pure Python, runs anywhere)")

code(
    """\
def load_distress_report(path):
    records = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            distress_types = [t for t in row["distress_types_present"].split("|") if t]
            records[row["image"]] = {
                "condition_score": float(row["condition_score"]),
                "distress_types_present": distress_types,
            }
    return records

def stem(image_name):
    return Path(image_name).stem

segment_join_path = OUT_DIR / "image_segment_join.csv"
all_segment_ids_path = OUT_DIR / "all_segment_ids.csv"  # optional

if not DISTRESS_REPORT.exists() or not segment_join_path.exists():
    print(f"Missing input: need {DISTRESS_REPORT} (Phase 3) and {segment_join_path} (Step 1, "
          "or tools/generate_synthetic_gis_data.py).")
else:
    distress_by_stem = {stem(name): rec for name, rec in load_distress_report(DISTRESS_REPORT).items()}
    with open(segment_join_path, newline="") as f:
        join_rows = list(csv.DictReader(f))

    all_segment_ids = None
    if all_segment_ids_path.exists():
        with open(all_segment_ids_path, newline="") as f:
            all_segment_ids = {row["segment_id"] for row in csv.DictReader(f)}

    by_segment = defaultdict(list)
    unmatched_count = 0
    unscored_count = 0
    for row in join_rows:
        matched = row["matched"].strip().lower() == "true"
        if not matched or not row["segment_id"]:
            unmatched_count += 1
            continue
        record = distress_by_stem.get(stem(row["image_name"]))
        if record is None:
            unscored_count += 1
            continue
        by_segment[row["segment_id"]].append(record)

    segment_ids = set(by_segment)
    if all_segment_ids is not None:
        segment_ids |= all_segment_ids

    summary_rows = []
    for segment_id in sorted(segment_ids):
        records = by_segment.get(segment_id, [])
        if not records:
            summary_rows.append({
                "segment_id": segment_id, "image_count": 0, "mean_score": "",
                "min_score": "", "condition_category": "No Data", "dominant_distress_types": "",
            })
            continue
        scores = [r["condition_score"] for r in records]
        mean_score = round(sum(scores) / len(scores), 2)
        distress_counter = Counter(t for r in records for t in r["distress_types_present"])
        summary_rows.append({
            "segment_id": segment_id,
            "image_count": len(records),
            "mean_score": mean_score,
            "min_score": min(scores),
            "condition_category": condition_category(mean_score),
            "dominant_distress_types": "|".join(t for t, _ in distress_counter.most_common()),
        })

    csv_path = OUT_DIR / "segment_condition_summary.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["segment_id", "image_count", "mean_score", "min_score", "condition_category", "dominant_distress_types"])
        writer.writeheader()
        writer.writerows(summary_rows)

    scored_segments = [r for r in summary_rows if r["image_count"] > 0]
    category_counts = Counter(r["condition_category"] for r in scored_segments)
    overall_mean = round(sum(r["mean_score"] for r in scored_segments) / len(scored_segments), 2) if scored_segments else None

    network_summary = {
        "segments_with_data": len(scored_segments),
        "segments_no_data": len(summary_rows) - len(scored_segments),
        "unmatched_images": unmatched_count,
        "images_missing_condition_score": unscored_count,
        "overall_mean_score": overall_mean,
        "condition_category_distribution": dict(category_counts),
    }
    with open(OUT_DIR / "network_summary.json", "w") as f:
        json.dump(network_summary, f, indent=2)

    for row in summary_rows:
        print(row)
    print()
    print(json.dumps(network_summary, indent=2))
    print(f"\\nwrote segment summaries -> {csv_path}")"""
)

md(
    """\
## Step 3 -- export condition-attributed road network (ArcGIS Pro only)

Joins `segment_condition_summary.csv` onto the road network feature
class's geometry and exports it, ready to load into ArcGIS Pro or publish
as a web map layer."""
)

code(
    """\
segment_summary_csv = OUT_DIR / "segment_condition_summary.csv"
out_fc = OUT_DIR / "road_network_condition.shp"

if ARCPY_AVAILABLE and segment_summary_csv.exists():
    arcpy.conversion.TableToTable(str(segment_summary_csv), arcpy.env.scratchGDB, "phase4_segment_summary")
    summary_table = str(Path(arcpy.env.scratchGDB) / "phase4_segment_summary")

    arcpy.management.CopyFeatures(ROAD_NETWORK_FC, str(out_fc))
    arcpy.management.JoinField(
        str(out_fc), SEGMENT_ID_FIELD, summary_table, "segment_id",
        ["image_count", "mean_score", "min_score", "condition_category", "dominant_distress_types"],
    )
    print(f"wrote condition-attributed road network -> {out_fc}")
else:
    print("Skipping Step 3 (arcpy unavailable or segment_condition_summary.csv missing).")

print("\\nPhase 4 complete.")"""
)

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.9"},
}

out_path = Path(__file__).resolve().parent / "Phase4_GIS_Integration.ipynb"
with open(out_path, "w") as f:
    json.dump(nb, f, indent=1)
    f.write("\n")

print(f"wrote {out_path} ({len(cells)} cells)")
