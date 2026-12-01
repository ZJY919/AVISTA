from __future__ import annotations

from .common import build_scenario


DATASET_NAME = "Avito"

# Matches AvitoConCatImageDataset in Avito/data/dataset.py.
AVITO_FEATURE_ORDER = [
    "desc_nwords",
    "price_new",
    "region",
    "city",
    "parent_category_name",
    "category_name",
    "param_1",
    "param_2",
    "param_3",
    "item_seq_number",
    "user_type",
    "image_top_1",
    "activation_weekday",
]

# Avito is weaker in terms of truly distinct sources, so we use a
# difficulty-aware simulation rather than a strong multi-source narrative.
AVITO_FEATURE_GROUPS = {
    "direct_listing_core": [
        "price_new",
        "region",
        "city",
        "parent_category_name",
        "category_name",
        "item_seq_number",
        "user_type",
        "activation_weekday",
    ],
    "optional_listing_details": [
        "param_1",
        "param_2",
        "param_3",
    ],
    "derived_text_signal": [
        "desc_nwords",
    ],
    "platform_aux_signal": [
        "image_top_1",
    ],
}

AVITO_GROUP_DESCRIPTIONS = {
    "direct_listing_core": (
        "Core listing metadata that is directly available in the advertisement "
        "record and should be the cheapest."
    ),
    "optional_listing_details": (
        "Optional item-specific parameters that may be sparsely filled or require "
        "extra listing detail, so they are moderately expensive."
    ),
    "derived_text_signal": (
        "Text-derived statistics computed from the item description."
    ),
    "platform_aux_signal": (
        "Auxiliary platform metadata such as image_top_1, treated as a more "
        "processed signal than core listing fields."
    ),
}

AVITO_SCENARIO_GROUP_COSTS = {
    "uniform": {
        "direct_listing_core": 1,
        "optional_listing_details": 1,
        "derived_text_signal": 1,
        "platform_aux_signal": 1,
    },
    "difficulty_aware": {
        "direct_listing_core": 1,
        "optional_listing_details": 2,
        "derived_text_signal": 2,
        "platform_aux_signal": 2,
    },
    "hard_difficulty_aware": {
        "direct_listing_core": 1,
        "optional_listing_details": 3,
        "derived_text_signal": 3,
        "platform_aux_signal": 4,
    },
}

AVITO_SCENARIOS = {
    name: build_scenario(
        dataset=DATASET_NAME,
        feature_order=AVITO_FEATURE_ORDER,
        feature_groups=AVITO_FEATURE_GROUPS,
        group_costs=group_costs,
        group_descriptions=AVITO_GROUP_DESCRIPTIONS,
    )
    for name, group_costs in AVITO_SCENARIO_GROUP_COSTS.items()
}

