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


def unified_index(dataset_label: str, mapping: dict):
    """Look up a dataset-native label in `mapping` and return
    (unified_class_name, unified_class_index), or None if the label
    isn't part of the unified taxonomy (dropped)."""
    unified_name = mapping.get(dataset_label)
    if unified_name is None:
        return None
    return unified_name, CLASS_TO_INDEX[unified_name]
