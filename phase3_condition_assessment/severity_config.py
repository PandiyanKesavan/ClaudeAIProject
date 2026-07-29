"""
Distress severity weights and condition-score bands used to turn Phase 2
model predictions into a per-image (or per-segment) condition score.

This is a configurable heuristic tuned for relative ordering (which images
are worse than others), NOT a validated pavement-engineering standard --
it is deliberately not calibrated to ASTM D6433 PCI or any agency's rating
manual. Treat SEVERITY_WEIGHTS as a starting point to be recalibrated
against your agency's own condition ratings once you have some ground
truth to compare against.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "phase1_dataset_prep"))
from taxonomy_config import UNIFIED_CLASSES  # noqa: E402

# How much a single class contributes to condition-score deductions,
# relative to the others. Higher = treated as more severe distress.
SEVERITY_WEIGHTS = {
    "background": 0,
    "longitudinal_crack": 2,
    "transverse_crack": 2,
    "alligator_crack": 5,
    "block_crack": 3,
    "pothole": 8,
    "raveling": 3,
    "rutting": 6,
    "patching": 1,  # already repaired -- treated as low severity
}

assert set(SEVERITY_WEIGHTS) == set(UNIFIED_CLASSES), (
    "SEVERITY_WEIGHTS must have exactly one entry per class in "
    "phase1_dataset_prep/taxonomy_config.py's UNIFIED_CLASSES"
)

# Per-class deduction is capped at weight * DEDUCTION_CAP_MULTIPLIER, so one
# very severe/widespread class alone can pull a score down a lot, but a
# handful of small classes can't stack up to more than 100 the moment
# there are more than a couple of them.
DEDUCTION_CAP_MULTIPLIER = 10

# Relative contribution of instance count vs. affected-area fraction to a
# class's raw deduction, before the per-class cap above is applied:
#   raw_deduction = weight * (COUNT_FACTOR * instance_count + AREA_FACTOR * area_fraction)
COUNT_FACTOR = 2
AREA_FACTOR = 30

# (low, high, label) condition bands the final 0-100 score is classified
# into, low/high inclusive. Modeled loosely on common PCI-style rating
# bands, not a reproduction of any specific standard.
CONDITION_BANDS = [
    (85, 100, "Good"),
    (70, 84, "Satisfactory"),
    (55, 69, "Fair"),
    (40, 54, "Poor"),
    (25, 39, "Very Poor"),
    (0, 24, "Failed"),
]


def condition_category(score: float) -> str:
    for low, high, label in CONDITION_BANDS:
        if low <= score <= high:
            return label
    raise ValueError(f"score {score} out of expected 0-100 range")
