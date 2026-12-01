from __future__ import annotations

from .common import build_scenario


DATASET_NAME = "CXR8Meta"

# Matches CXR8MetaConCatImageDataset in cleaned/data/all_dataset.py.
# Continuous features are followed by categorical features.
CXR8_META_FEATURE_ORDER = [
    "Follow-up #",
    "Patient Age",
    "OriginalImage[Width",
    "Height]",
    "OriginalImagePixelSpacing[x",
    "y]",
    "Patient Gender",
    "View Position",
]

CXR8_META_FEATURE_GROUPS = {
    "study_history_metadata": [
        "Follow-up #",
    ],
    "image_acquisition_metadata": [
        "OriginalImage[Width",
        "Height]",
        "OriginalImagePixelSpacing[x",
        "y]",
        "View Position",
    ],
    "patient_demographics": [
        "Patient Age",
        "Patient Gender",
    ],
}

CXR8_META_GROUP_DESCRIPTIONS = {
    "study_history_metadata": (
        "Longitudinal study-history lookup used only to determine examination order."
    ),
    "image_acquisition_metadata": (
        "DICOM/acquisition metadata available with the image record, including "
        "view position and acquisition geometry."
    ),
    "patient_demographics": (
        "Basic patient-level demographic metadata available before additional "
        "label-related findings are queried."
    ),
}

CXR8_META_SCENARIO_GROUP_COSTS = {
    "uniform": {
        "study_history_metadata": 1,
        "image_acquisition_metadata": 1,
        "patient_demographics": 1,
    },
    "source_aware": {
        "study_history_metadata": 3,
        "image_acquisition_metadata": 1,
        "patient_demographics": 1,
    },
    "hard_source_aware": {
        "study_history_metadata": 4,
        "image_acquisition_metadata": 1,
        "patient_demographics": 2,
    },
}

CXR8_META_SCENARIOS = {
    name: build_scenario(
        dataset=DATASET_NAME,
        feature_order=CXR8_META_FEATURE_ORDER,
        feature_groups=CXR8_META_FEATURE_GROUPS,
        group_costs=group_costs,
        group_descriptions=CXR8_META_GROUP_DESCRIPTIONS,
    )
    for name, group_costs in CXR8_META_SCENARIO_GROUP_COSTS.items()
}
