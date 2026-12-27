"""
Unified distress taxonomy and per-dataset label mappings.

This is the single source of truth for class names/indices used across every
Phase 1 script and the Phase1_Dataset_Preparation.ipynb notebook. Any new
source dataset gets its own `<DATASET>_LABEL_MAP` dict here, mapping that
dataset's native label strings to one of UNIFIED_CLASSES (or None to drop
the annotation, e.g. distress types the unified taxonomy doesn't cover yet).
"""

DATASET_LICENSES = {
    "rdd2022": "CC BY-SA 4.0 -- Arya et al., attribution required if redistributing the dataset/derivatives",
    "roboflow_crack_seg": "Check the specific license tag on the Roboflow Universe dataset page before use (varies by uploader; commonly CC BY 4.0)",
    "pavetrack_od": "CC0 1.0 Universal (Public Domain Dedication) -- confirmed against both the Science Data Bank record and the Stanford DataWorks catalog listing. DOI: 10.57760/sciencedb.20383. Not legally required, but cite the DOI as good practice.",
    "attain": "CC BY 4.0 -- Attain Lab. Attribution IS required: credit the dataset and link to the license when sharing/redistributing. Using WS_V2.0 variant only. https://attain.aut.ac.ir/Datasets",
    "rutting_sekilab": "CC BY 4.0 -- confirmed via the dataset's own Mendeley Data page license popup (not the associated paper, which is separately CC BY-SA 4.0 -- the data and paper licenses differ). Attribution required. DOI: 10.17632/v8mbnvx8pv.1",
}

UNIFIED_CLASSES = [
    "background",
    "longitudinal_crack",
    "transverse_crack",
    "alligator_crack",
    "block_crack",
    "pothole",
    "raveling",
    "rutting",
    "patching",
]

CLASS_TO_INDEX = {name: i for i, name in enumerate(UNIFIED_CLASSES)}

# RDD2022 (Road Damage Dataset) label codes -> unified taxonomy.
# D43/D44 (crosswalk blur / whiteline blur) are not pavement distress, so
# they map to None and get dropped during conversion.
RDD_LABEL_MAP = {
    "D00": "longitudinal_crack",
    "D01": "longitudinal_crack",
    "D10": "transverse_crack",
    "D11": "transverse_crack",
    "D20": "alligator_crack",
    "D40": "pothole",
    "D43": None,
    "D44": None,
}

ROBOFLOW_SEG_LABEL_MAP = {
    "crack": "longitudinal_crack",
    "Crack": "longitudinal_crack",
}

# PaveTrack_OD (object detection split) native class names -> unified
# taxonomy. Keys are lowercase -- 02b_convert_pavetrack.py normalizes to
# lowercase before lookup, since PaveTrack's own class lists have been
# observed to be inconsistent in casing between dataset variants.
#
# PaveTrack's US and China regional splits use DIFFERENT YOLO class-index
# orderings (confirmed via the GitHub mirror's METADATA.json -- there is no
# single data.yaml), so 02b_convert_pavetrack.py resolves each region's
# numeric class index to its native name first, then looks it up here.
#
# "crack" (generic, no longitudinal/transverse orientation given) is
# deliberately dropped: longitudinal_crack and transverse_crack are already
# well represented from RDD2022, so adding thousands more unoriented crack
# instances would worsen class imbalance rather than help it.
PAVETRACK_LABEL_MAP = {
    "crack": None,
    "pothole": "pothole",
    "patched crack": "patching",
    "patched pothole": "patching",
    "clay-patched crack": "patching",  # US split only
    "alligator crack": "alligator_crack",  # China split only
    "patched alligator crack": "patching",  # China split only -- repaired, so patching not alligator_crack
    "manhole": None,
    "street waste": None,
    "speed bump": None,
    "puddle": None,
}

# Attain's WS_V2.0 variant (PASCAL VOC-style XML, 17 classes: distress type
# + severity, e.g. "Alligator crack - High") -> unified taxonomy. Keys are
# lowercase -- 02c_convert_attain.py normalizes to lowercase before lookup,
# same reasoning as PAVETRACK_LABEL_MAP (a sibling Attain variant, WS_V1.0,
# was observed to have inconsistent casing for the same class, e.g.
# "Alligator crack - low" vs "Alligator crack - Low").
#
# Severity (High/Low) is not part of UNIFIED_CLASSES, so both severities of
# a given distress type map to the same unified class.
#
# Dropped by explicit decision, not oversight:
#   - "linear crack" (no longitudinal/transverse orientation given) --
#     same reasoning as PaveTrack's generic "crack": those classes are
#     already well represented from RDD2022.
#   - "weathering" -- arguably similar to raveling in some pavement
#     distress manuals, but kept separate/dropped rather than merged, so
#     "raveling" instance counts only reflect genuine "Raveling" labels.
#   - "faded marking", "lane shoulder drop-off" -- not pavement distress
#     types in UNIFIED_CLASSES at all (marking/edge condition, not cracking
#     or surface deterioration).
ATTAIN_WS_V2_LABEL_MAP = {
    "alligator crack - high": "alligator_crack",
    "alligator crack - low": "alligator_crack",
    "block crack - high": "block_crack",
    "block crack - low": "block_crack",
    "faded marking - high": None,
    "faded marking - low": None,
    "lane shoulder drop-off - high": None,
    "linear crack - high": None,
    "linear crack - low": None,
    "patch and utility cut- high": "patching",
    "patch and utility cut- low": "patching",
    "pothole - high": "pothole",
    "pothole - low": "pothole",
    "raveling - high": "raveling",
    "raveling - low": "raveling",
    "weathering - high": None,
    "weathering - low": None,
}


def unified_index(dataset_label: str, mapping: dict):
    """Look up a dataset-native label in `mapping` and return
    (unified_class_name, unified_class_index), or None if the label
    isn't part of the unified taxonomy (dropped)."""
    unified_name = mapping.get(dataset_label)
    if unified_name is None:
        return None
    return unified_name, CLASS_TO_INDEX[unified_name]
