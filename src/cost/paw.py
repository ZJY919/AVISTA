from __future__ import annotations

from .common import build_scenario


DATASET_NAME = "Paw"

# Matches PetFinderPawpularityConCatImageDataset in
# petfinder_pawpularity/data/dataset.py.
PAW_FEATURE_ORDER = [
    "Subject Focus",
    "Eyes",
    "Face",
    "Near",
    "Action",
    "Accessory",
    "Group",
    "Collage",
    "Human",
    "Occlusion",
    "Info",
    "Blur",
]

# All Paw features are annotated from the same image source, so the simulated
# cost is best interpreted as annotation / judgment difficulty rather than
# cross-source acquisition burden.
PAW_FEATURE_GROUPS = {
    "direct_visual_cues": [
        "Subject Focus",
        "Eyes",
        "Face",
        "Near",
        "Human",
        "Blur",
    ],
    "contextual_semantics": [
        "Action",
        "Accessory",
        "Group",
        "Collage",
    ],
    "subjective_assessment": [
        "Occlusion",
        "Info",
    ],
}

PAW_GROUP_DESCRIPTIONS = {
    "direct_visual_cues": (
        "Low-cost visual cues that can be judged almost immediately from the "
        "image without much contextual reasoning."
    ),
    "contextual_semantics": (
        "Moderate-cost semantic tags that require broader scene inspection or "
        "multi-object reasoning."
    ),
    "subjective_assessment": (
        "Higher-cost quality / interpretability tags that depend on more "
        "subjective annotation judgment."
    ),
}

PAW_SCENARIO_GROUP_COSTS = {
    "uniform": {
        "direct_visual_cues": 1,
        "contextual_semantics": 1,
        "subjective_assessment": 1,
    },
    "difficulty_aware": {
        "direct_visual_cues": 1,
        "contextual_semantics": 2,
        "subjective_assessment": 3,
    },
    "hard_difficulty_aware": {
        "direct_visual_cues": 1,
        "contextual_semantics": 3,
        "subjective_assessment": 4,
    },
}

PAW_SCENARIOS = {
    name: build_scenario(
        dataset=DATASET_NAME,
        feature_order=PAW_FEATURE_ORDER,
        feature_groups=PAW_FEATURE_GROUPS,
        group_costs=group_costs,
        group_descriptions=PAW_GROUP_DESCRIPTIONS,
    )
    for name, group_costs in PAW_SCENARIO_GROUP_COSTS.items()
}
