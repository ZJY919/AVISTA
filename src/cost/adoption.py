from __future__ import annotations

from .common import build_scenario


DATASET_NAME = "Adoption"

# Matches PetFinderConCatImageDataset in petfinder/data/dataset.py.
ADOPTION_FEATURE_ORDER = [
    "Age",
    "Quantity",
    "Fee",
    "VideoAmt",
    "PhotoAmt",
    "desc_length",
    "average_word_length",
    "magnitude",
    "desc_words",
    "score",
    "Type",
    "Breed1",
    "Breed2",
    "Gender",
    "Color1",
    "Color2",
    "Color3",
    "MaturitySize",
    "FurLength",
    "Vaccinated",
    "Dewormed",
    "Sterilized",
    "Health",
    "State",
]

# Provenance + burden-aware grouping:
# - basic_profile: intake-form attributes that are directly available
# - health_status: still from the main record, but typically require stronger confirmation
# - media_metadata: depends on uploaded media assets
# - description_stats: derived from the description text field
# - sentiment_signals: derived from a separate sentiment JSON source
ADOPTION_FEATURE_GROUPS = {
    "basic_profile": [
        "Age",
        "Quantity",
        "Fee",
        "Type",
        "Breed1",
        "Breed2",
        "Gender",
        "Color1",
        "Color2",
        "Color3",
        "MaturitySize",
        "FurLength",
        "State",
    ],
    "health_status": [
        "Vaccinated",
        "Dewormed",
        "Sterilized",
        "Health",
    ],
    "media_metadata": [
        "VideoAmt",
        "PhotoAmt",
    ],
    "description_stats": [
        "desc_length",
        "average_word_length",
        "desc_words",
    ],
    "sentiment_signals": [
        "magnitude",
        "score",
    ],
}

ADOPTION_GROUP_DESCRIPTIONS = {
    "basic_profile": (
        "Core intake-form attributes that are directly available at listing time."
    ),
    "health_status": (
        "Health-related fields that are available in the main form but often "
        "require stronger verification and are treated as more expensive."
    ),
    "media_metadata": (
        "Media-derived counters that depend on uploaded photo/video assets."
    ),
    "description_stats": (
        "Cheap derived statistics from the description text field."
    ),
    "sentiment_signals": (
        "Features derived from a separate sentiment-analysis JSON source."
    ),
}

ADOPTION_SCENARIO_GROUP_COSTS = {
    "uniform": {
        "basic_profile": 1,
        "health_status": 1,
        "media_metadata": 1,
        "description_stats": 1,
        "sentiment_signals": 1,
    },
    "source_aware": {
        "basic_profile": 1,
        "health_status": 3,
        "media_metadata": 2,
        "description_stats": 2,
        "sentiment_signals": 4,
    },
    "hard_source_aware": {
        "basic_profile": 1,
        "health_status": 4,
        "media_metadata": 2,
        "description_stats": 3,
        "sentiment_signals": 5,
    },
}

ADOPTION_SCENARIOS = {
    name: build_scenario(
        dataset=DATASET_NAME,
        feature_order=ADOPTION_FEATURE_ORDER,
        feature_groups=ADOPTION_FEATURE_GROUPS,
        group_costs=group_costs,
        group_descriptions=ADOPTION_GROUP_DESCRIPTIONS,
    )
    for name, group_costs in ADOPTION_SCENARIO_GROUP_COSTS.items()
}

