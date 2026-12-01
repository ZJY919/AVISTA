from __future__ import annotations

from .common import build_scenario


DATASET_NAME = "DVM"

# Matches DVMConCatImageDataset in DVM/data/dataset.py.
DVM_FEATURE_ORDER = [
    "Width",
    "Length",
    "Height",
    "Wheelbase",
    "Price",
    "Adv_year",
    "Reg_year",
    "Adv_month",
    "Runned_Miles",
    "Seat_num",
    "Door_num",
    "Engin_size",
    "Entry_price",
    "Bodytype",
    "Gearbox",
    "Fuel_type",
]

# Provenance-aware grouping:
# - listing_core: directly available from the advertisement record
# - spec_sheet: structured vehicle specification fields from the richer ad/spec table
# - market_reference: external market reference price merged from Price_table
DVM_FEATURE_GROUPS = {
    "listing_core": [
        "Price",
        "Adv_year",
        "Reg_year",
        "Adv_month",
        "Runned_Miles",
        "Bodytype",
        "Gearbox",
        "Fuel_type",
    ],
    "spec_sheet": [
        "Width",
        "Length",
        "Height",
        "Wheelbase",
        "Seat_num",
        "Door_num",
        "Engin_size",
    ],
    "market_reference": [
        "Entry_price",
    ],
}

DVM_GROUP_DESCRIPTIONS = {
    "listing_core": (
        "Ad-level fields that are directly listed in the advertisement record "
        "and are the cheapest to obtain."
    ),
    "spec_sheet": (
        "Vehicle specification fields that behave like a secondary spec lookup "
        "or richer structured parsing step."
    ),
    "market_reference": (
        "External market reference price merged from Price_table; treated as the "
        "most expensive source in the processed pipeline."
    ),
}

DVM_SCENARIO_GROUP_COSTS = {
    "uniform": {
        "listing_core": 1,
        "spec_sheet": 1,
        "market_reference": 1,
    },
    "source_aware": {
        "listing_core": 1,
        "spec_sheet": 2,
        "market_reference": 4,
    },
    "hard_source_aware": {
        "listing_core": 1,
        "spec_sheet": 3,
        "market_reference": 5,
    },
}

DVM_SCENARIOS = {
    name: build_scenario(
        dataset=DATASET_NAME,
        feature_order=DVM_FEATURE_ORDER,
        feature_groups=DVM_FEATURE_GROUPS,
        group_costs=group_costs,
        group_descriptions=DVM_GROUP_DESCRIPTIONS,
    )
    for name, group_costs in DVM_SCENARIO_GROUP_COSTS.items()
}

