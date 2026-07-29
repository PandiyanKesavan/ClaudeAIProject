"""
Phase 4, Step 2 -- aggregate Phase 3's per-image condition scores up to
per-road-segment condition summaries, using Step 1's image -> segment join,
and roll those up into a network-level summary.

Pure Python -- no arcpy dependency, runs anywhere.

Reads:
    --distress-report   Phase 3's distress_report.csv
                         (image, condition_score, condition_category, distress_types_present)
    --segment-join       Step 1's image_segment_join.csv
                         (image_name, segment_id, distance_to_segment_m, matched)
    --all-segment-ids    optional CSV with a segment_id column covering
                         every segment in the network, so segments with zero
                         images still appear (as "No Data") instead of being
                         silently omitted from the summary

Writes:
    outputs/segment_condition_summary.csv -- one row per segment_id:
        segment_id, image_count, mean_score, min_score, condition_category,
        dominant_distress_types
    outputs/network_summary.json -- network-wide rollup

Usage:
    python 02_aggregate_segment_scores.py [--distress-report PATH] [--segment-join PATH]
        [--all-segment-ids PATH] [--out-dir PATH]
"""
import argparse
import csv
import json
import sys
from collections import defaultdict, Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gis_config import OUT_DIR, DEFAULT_DISTRESS_REPORT

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "phase3_condition_assessment"))
from severity_config import condition_category  # noqa: E402

DEFAULT_SEGMENT_JOIN = OUT_DIR / "image_segment_join.csv"


def load_distress_report(path: Path):
    records = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            distress_types = [t for t in row["distress_types_present"].split("|") if t]
            records[row["image"]] = {
                "condition_score": float(row["condition_score"]),
                "distress_types_present": distress_types,
            }
    return records


def load_segment_join(path: Path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_all_segment_ids(path):
    if path is None:
        return None
    with open(path, newline="") as f:
        return {row["segment_id"] for row in csv.DictReader(f)}


def stem(image_name: str) -> str:
    return Path(image_name).stem


def main(distress_report_path: Path, segment_join_path: Path, all_segment_ids_path: Path, out_dir: Path):
    if not distress_report_path.exists():
        print(f"distress report not found: {distress_report_path} -- run Phase 3 first.")
        return
    if not segment_join_path.exists():
        print(
            f"segment join not found: {segment_join_path} -- run 01_join_images_to_segments.py "
            "first (or tools/generate_synthetic_gis_data.py to test this step without arcpy)."
        )
        return

    distress_by_stem = {stem(name): rec for name, rec in load_distress_report(distress_report_path).items()}
    join_rows = load_segment_join(segment_join_path)
    all_segment_ids = load_all_segment_ids(all_segment_ids_path)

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

    out_dir.mkdir(parents=True, exist_ok=True)

    segment_ids = set(by_segment)
    if all_segment_ids is not None:
        segment_ids |= all_segment_ids

    summary_rows = []
    for segment_id in sorted(segment_ids):
        records = by_segment.get(segment_id, [])
        if not records:
            summary_rows.append(
                {
                    "segment_id": segment_id,
                    "image_count": 0,
                    "mean_score": "",
                    "min_score": "",
                    "condition_category": "No Data",
                    "dominant_distress_types": "",
                }
            )
            continue

        scores = [r["condition_score"] for r in records]
        mean_score = round(sum(scores) / len(scores), 2)
        min_score = min(scores)
        distress_counter = Counter(t for r in records for t in r["distress_types_present"])
        summary_rows.append(
            {
                "segment_id": segment_id,
                "image_count": len(records),
                "mean_score": mean_score,
                "min_score": min_score,
                "condition_category": condition_category(mean_score),
                "dominant_distress_types": "|".join(t for t, _ in distress_counter.most_common()),
            }
        )

    csv_path = out_dir / "segment_condition_summary.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "segment_id",
                "image_count",
                "mean_score",
                "min_score",
                "condition_category",
                "dominant_distress_types",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    scored_segments = [r for r in summary_rows if r["image_count"] > 0]
    category_counts = Counter(r["condition_category"] for r in scored_segments)
    overall_mean = (
        round(sum(r["mean_score"] for r in scored_segments) / len(scored_segments), 2) if scored_segments else None
    )

    network_summary = {
        "segments_with_data": len(scored_segments),
        "segments_no_data": len(summary_rows) - len(scored_segments),
        "unmatched_images": unmatched_count,
        "images_missing_condition_score": unscored_count,
        "overall_mean_score": overall_mean,
        "condition_category_distribution": dict(category_counts),
    }
    json_path = out_dir / "network_summary.json"
    with open(json_path, "w") as f:
        json.dump(network_summary, f, indent=2)

    print(f"wrote {len(summary_rows)} segment summaries -> {csv_path}")
    print(f"wrote network summary -> {json_path}")
    print(json.dumps(network_summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--distress-report", type=Path, default=DEFAULT_DISTRESS_REPORT)
    parser.add_argument("--segment-join", type=Path, default=DEFAULT_SEGMENT_JOIN)
    parser.add_argument(
        "--all-segment-ids",
        type=Path,
        default=None,
        help="Optional CSV with a segment_id column covering every segment in the network.",
    )
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    main(args.distress_report, args.segment_join, args.all_segment_ids, args.out_dir)
