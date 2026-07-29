"""
Phase 4, Step 1 -- join each survey image to its nearest road segment.

Reads:
    --image-locations  CSV with columns: image_name, lat, lon
    --road-network      a road segment feature class or shapefile, with a
                         unique ID field (--segment-id-field, default
                         "segment_id")

Writes:
    outputs/image_segment_join.csv -- image_name, segment_id,
        distance_to_segment_m, matched (False if beyond --max-distance)

Requires ArcGIS Pro's Python environment -- arcpy is not pip-installable
standalone. The exact arcpy call signatures below (GenerateNearTable,
XYTableToPoint) are written against the documented API but have not been
executed against a real ArcGIS Pro install or geodatabase; double check
field names/behavior against your ArcGIS Pro version before relying on
this in production. Use tools/generate_synthetic_gis_data.py +
02_aggregate_segment_scores.py to test the rest of the pipeline without
arcpy.

Usage:
    python 01_join_images_to_segments.py --image-locations PATH --road-network PATH
        [--segment-id-field FIELD] [--out-dir PATH] [--max-distance METERS]
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gis_config import OUT_DIR, SEGMENT_ID_FIELD, MAX_JOIN_DISTANCE_METERS

try:
    import arcpy

    ARCPY_AVAILABLE = True
except ImportError:
    ARCPY_AVAILABLE = False


def main(image_locations_csv: Path, road_network_fc: str, segment_id_field: str, out_dir: Path, max_distance: float):
    if not image_locations_csv.exists():
        print(f"image locations CSV not found: {image_locations_csv}")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    if not ARCPY_AVAILABLE:
        print(
            "arcpy not found in this environment. This step only runs inside "
            "ArcGIS Pro's Python environment. Use "
            "tools/generate_synthetic_gis_data.py to produce a stand-in "
            "image_segment_join.csv and test 02_aggregate_segment_scores.py "
            "without arcpy."
        )
        return

    scratch_gdb = arcpy.env.scratchGDB
    points_fc = str(Path(scratch_gdb) / "phase4_image_points")
    arcpy.management.XYTableToPoint(
        str(image_locations_csv), points_fc, "lon", "lat", coordinate_system=arcpy.SpatialReference(4326)
    )

    near_table = str(Path(scratch_gdb) / "phase4_image_near_segments")
    arcpy.analysis.GenerateNearTable(
        points_fc,
        road_network_fc,
        near_table,
        closest="CLOSEST",
        closest_count=1,
        method="GEODESIC",
        distance_unit="Meters",
    )

    oid_field = arcpy.Describe(road_network_fc).OIDFieldName
    segment_id_by_oid = {}
    with arcpy.da.SearchCursor(road_network_fc, [oid_field, segment_id_field]) as cursor:
        for oid, seg_id in cursor:
            segment_id_by_oid[oid] = seg_id

    points_oid_field = arcpy.Describe(points_fc).OIDFieldName
    image_name_by_oid = {}
    with arcpy.da.SearchCursor(points_fc, [points_oid_field, "image_name"]) as cursor:
        for oid, image_name in cursor:
            image_name_by_oid[oid] = image_name

    rows = []
    with arcpy.da.SearchCursor(near_table, ["IN_FID", "NEAR_FID", "NEAR_DIST"]) as cursor:
        for in_fid, near_fid, near_dist in cursor:
            image_name = image_name_by_oid.get(in_fid)
            segment_id = segment_id_by_oid.get(near_fid)
            if image_name is None or segment_id is None:
                continue
            matched = near_dist <= max_distance
            rows.append(
                {
                    "image_name": image_name,
                    "segment_id": segment_id if matched else "",
                    "distance_to_segment_m": round(near_dist, 2),
                    "matched": matched,
                }
            )

    out_path = out_dir / "image_segment_join.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_name", "segment_id", "distance_to_segment_m", "matched"])
        writer.writeheader()
        writer.writerows(rows)

    unmatched = sum(1 for r in rows if not r["matched"])
    print(f"joined {len(rows)} images to segments ({unmatched} beyond {max_distance}m, left unmatched)")
    print(f"wrote -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image-locations", type=Path, required=True)
    parser.add_argument("--road-network", type=str, required=True, help="Path to a road segment feature class or shapefile.")
    parser.add_argument("--segment-id-field", type=str, default=SEGMENT_ID_FIELD)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--max-distance", type=float, default=MAX_JOIN_DISTANCE_METERS)
    args = parser.parse_args()
    main(args.image_locations, args.road_network, args.segment_id_field, args.out_dir, args.max_distance)
