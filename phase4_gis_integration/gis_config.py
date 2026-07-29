"""
Shared paths and settings for Phase 4 GIS integration.
"""
from pathlib import Path

PHASE4_BASE = Path(__file__).resolve().parent
PHASE3_BASE = PHASE4_BASE.parent / "phase3_condition_assessment"

# Phase 3's per-image condition report.
DEFAULT_DISTRESS_REPORT = PHASE3_BASE / "reports" / "distress_report.csv"

OUT_DIR = PHASE4_BASE / "outputs"

# Field on the road network feature class that uniquely identifies each
# segment. Override with --segment-id-field if your network uses a
# different name (e.g. "ROUTE_ID", "OBJECTID").
SEGMENT_ID_FIELD = "segment_id"

# Images farther than this from the nearest road segment are left
# unmatched rather than silently assigned to a segment they aren't
# actually on (e.g. a photo taken off the roadway, or GPS drift).
MAX_JOIN_DISTANCE_METERS = 50.0
