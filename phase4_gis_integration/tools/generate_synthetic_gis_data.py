"""
Generate a fake image_locations.csv and a fake image_segment_join.csv (i.e.
a stand-in for what 01_join_images_to_segments.py would produce from arcpy)
so 02_aggregate_segment_scores.py can be exercised end-to-end without arcpy
or a real road network feature class.

Deliberately reuses the same image names as Phase 3's
tools/generate_synthetic_predictions.py (clean_00/01, light_00/01,
moderate_00/01, severe_00/01), spread across 3 road segments with
different mixes of condition, plus 2 extra segments with zero images to
exercise the "No Data" path:

    SEG-001: clean_00, clean_01, light_00       -- should end up in good shape
    SEG-002: light_01, moderate_00              -- mixed
    SEG-003: moderate_01, severe_00, severe_01  -- should end up in bad shape
    SEG-004, SEG-005: no images (No Data)

Usage:
    python tools/generate_synthetic_gis_data.py [--out-dir PATH]
"""
import argparse
import csv
from pathlib import Path

SEGMENT_ASSIGNMENTS = {
    "SEG-001": ["clean_00.jpg", "clean_01.jpg", "light_00.jpg"],
    "SEG-002": ["light_01.jpg", "moderate_00.jpg"],
    "SEG-003": ["moderate_01.jpg", "severe_00.jpg", "severe_01.jpg"],
}
NO_DATA_SEGMENTS = ["SEG-004", "SEG-005"]

# Arbitrary but distinct coordinates, one per segment, images on the same
# segment get a small offset so they aren't literally identical points.
SEGMENT_BASE_COORDS = {
    "SEG-001": (34.0500, -118.2500),
    "SEG-002": (34.0600, -118.2400),
    "SEG-003": (34.0700, -118.2300),
}


def main(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    locations_rows = []
    join_rows = []
    for segment_id, image_names in SEGMENT_ASSIGNMENTS.items():
        base_lat, base_lon = SEGMENT_BASE_COORDS[segment_id]
        for i, image_name in enumerate(image_names):
            lat = base_lat + i * 0.0002
            lon = base_lon + i * 0.0002
            locations_rows.append({"image_name": image_name, "lat": lat, "lon": lon})
            join_rows.append(
                {
                    "image_name": image_name,
                    "segment_id": segment_id,
                    "distance_to_segment_m": round(2.0 + i * 1.5, 2),
                    "matched": True,
                }
            )

    locations_path = out_dir / "image_locations.csv"
    with open(locations_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_name", "lat", "lon"])
        writer.writeheader()
        writer.writerows(locations_rows)

    join_path = out_dir / "image_segment_join.csv"
    with open(join_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_name", "segment_id", "distance_to_segment_m", "matched"])
        writer.writeheader()
        writer.writerows(join_rows)

    all_ids_path = out_dir / "all_segment_ids.csv"
    with open(all_ids_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["segment_id"])
        writer.writeheader()
        for segment_id in list(SEGMENT_ASSIGNMENTS) + NO_DATA_SEGMENTS:
            writer.writerow({"segment_id": segment_id})

    print(f"wrote {len(locations_rows)} image locations -> {locations_path}")
    print(f"wrote {len(join_rows)} join rows -> {join_path}")
    print(f"wrote {len(SEGMENT_ASSIGNMENTS) + len(NO_DATA_SEGMENTS)} segment ids -> {all_ids_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent.parent / "outputs")
    args = parser.parse_args()
    main(args.out_dir)
