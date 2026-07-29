"""
Phase 4, Step 3 -- join Step 2's segment_condition_summary.csv onto the
road network feature class's geometry and export a new feature
class/shapefile carrying the condition attributes, ready to load into
ArcGIS Pro or publish as a web map layer.

Requires ArcGIS Pro's Python environment -- arcpy is not pip-installable
standalone. Written against the documented arcpy API but not executed
against a real ArcGIS Pro install/geodatabase; verify field names and
behavior against your ArcGIS Pro version before relying on this in
production.

Usage:
    python 03_export_gis_layer.py --road-network PATH --segment-summary PATH
        [--segment-id-field FIELD] [--out-fc PATH]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gis_config import OUT_DIR, SEGMENT_ID_FIELD

try:
    import arcpy

    ARCPY_AVAILABLE = True
except ImportError:
    ARCPY_AVAILABLE = False

DEFAULT_SEGMENT_SUMMARY = OUT_DIR / "segment_condition_summary.csv"
DEFAULT_OUT_FC = OUT_DIR / "road_network_condition.shp"


def main(road_network_fc: str, segment_summary_csv: Path, segment_id_field: str, out_fc: Path):
    if not segment_summary_csv.exists():
        print(f"segment summary not found: {segment_summary_csv} -- run 02_aggregate_segment_scores.py first.")
        return

    out_fc.parent.mkdir(parents=True, exist_ok=True)

    if not ARCPY_AVAILABLE:
        print("arcpy not found in this environment. This step only runs inside ArcGIS Pro's Python environment.")
        return

    arcpy.conversion.TableToTable(str(segment_summary_csv), arcpy.env.scratchGDB, "phase4_segment_summary")
    summary_table = str(Path(arcpy.env.scratchGDB) / "phase4_segment_summary")

    arcpy.management.CopyFeatures(road_network_fc, str(out_fc))
    arcpy.management.JoinField(
        str(out_fc),
        segment_id_field,
        summary_table,
        "segment_id",
        ["image_count", "mean_score", "min_score", "condition_category", "dominant_distress_types"],
    )

    print(f"wrote condition-attributed road network -> {out_fc}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--road-network", type=str, required=True, help="Path to a road segment feature class or shapefile.")
    parser.add_argument("--segment-summary", type=Path, default=DEFAULT_SEGMENT_SUMMARY)
    parser.add_argument("--segment-id-field", type=str, default=SEGMENT_ID_FIELD)
    parser.add_argument("--out-fc", type=Path, default=DEFAULT_OUT_FC)
    args = parser.parse_args()
    main(args.road_network, args.segment_summary, args.segment_id_field, args.out_fc)
