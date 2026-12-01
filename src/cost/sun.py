from __future__ import annotations

from .common import build_feature_cost_scenario, build_scenario


DATASET_NAME = "SUN"

# Matches SUNConCatImageDataset in SUNAttribute/data/dataset.py.
# The original SUN attribute set has 102 attributes, but in this task
# "open area" is used as the prediction label, so the tabular feature set
# contains the remaining 101 attributes.
SUN_FEATURE_ORDER = [
    "sailing/ boating",
    "driving",
    "biking",
    "transporting things or people",
    "sunbathing",
    "vacationing/ touring",
    "hiking",
    "climbing",
    "camping",
    "reading",
    "studying/ learning",
    "teaching/ training",
    "research",
    "diving",
    "swimming",
    "bathing",
    "eating",
    "cleaning",
    "socializing",
    "congregating",
    "waiting in line/ queuing",
    "competing",
    "sports",
    "exercise",
    "playing",
    "gaming",
    "spectating/ being in an audience",
    "farming",
    "constructing/ building",
    "shopping",
    "medical activity",
    "working",
    "using tools",
    "digging",
    "conducting business",
    "praying",
    "fencing",
    "railing",
    "wire",
    "railroad",
    "trees",
    "grass",
    "vegetation",
    "shrubbery",
    "foliage",
    "leaves",
    "flowers",
    "asphalt",
    "pavement",
    "shingles",
    "carpet",
    "brick",
    "tiles",
    "concrete",
    "metal",
    "paper",
    "wood (not part of a tree)",
    "vinyl/ linoleum",
    "rubber/ plastic",
    "cloth",
    "sand",
    "rock/stone",
    "dirt/soil",
    "marble",
    "glass",
    "waves/ surf",
    "ocean",
    "running water",
    "still water",
    "ice",
    "snow",
    "clouds",
    "smoke",
    "fire",
    "natural light",
    "direct sun/sunny",
    "electric/indoor lighting",
    "aged/ worn",
    "glossy",
    "matte",
    "sterile",
    "moist/ damp",
    "dry",
    "dirty",
    "rusty",
    "warm",
    "cold",
    "natural",
    "man-made",
    "semi-enclosed area",
    "enclosed area",
    "far-away horizon",
    "no horizon",
    "rugged scene",
    "mostly vertical components",
    "mostly horizontal components",
    "symmetrical",
    "cluttered space",
    "scary",
    "soothing",
    "stressful",
]

SUN_FEATURE_GROUPS = {
    "activity_usage": [
        "sailing/ boating",
        "driving",
        "biking",
        "transporting things or people",
        "sunbathing",
        "vacationing/ touring",
        "hiking",
        "climbing",
        "camping",
        "reading",
        "studying/ learning",
        "teaching/ training",
        "research",
        "diving",
        "swimming",
        "bathing",
        "eating",
        "cleaning",
        "socializing",
        "congregating",
        "waiting in line/ queuing",
        "competing",
        "sports",
        "exercise",
        "playing",
        "gaming",
        "spectating/ being in an audience",
        "farming",
        "constructing/ building",
        "shopping",
        "medical activity",
        "working",
        "using tools",
        "digging",
        "conducting business",
        "praying",
        "fencing",
    ],
    "structures": [
        "railing",
        "wire",
        "railroad",
    ],
    "vegetation": [
        "trees",
        "grass",
        "vegetation",
        "shrubbery",
        "foliage",
        "leaves",
        "flowers",
    ],
    "surface_materials": [
        "asphalt",
        "pavement",
        "shingles",
        "carpet",
        "brick",
        "tiles",
        "concrete",
        "metal",
        "paper",
        "wood (not part of a tree)",
        "vinyl/ linoleum",
        "rubber/ plastic",
        "cloth",
        "sand",
        "rock/stone",
        "dirt/soil",
        "marble",
        "glass",
    ],
    "water_weather_light": [
        "waves/ surf",
        "ocean",
        "running water",
        "still water",
        "ice",
        "snow",
        "clouds",
        "smoke",
        "fire",
        "natural light",
        "direct sun/sunny",
        "electric/indoor lighting",
    ],
    "appearance_state": [
        "aged/ worn",
        "glossy",
        "matte",
        "sterile",
        "moist/ damp",
        "dry",
        "dirty",
        "rusty",
        "warm",
        "cold",
        "natural",
        "man-made",
    ],
    "spatial_layout_affect": [
        "semi-enclosed area",
        "enclosed area",
        "far-away horizon",
        "no horizon",
        "rugged scene",
        "mostly vertical components",
        "mostly horizontal components",
        "symmetrical",
        "cluttered space",
        "scary",
        "soothing",
        "stressful",
    ],
}

SUN_GROUP_DESCRIPTIONS = {
    "activity_usage": (
        "Human activity and scene-usage attributes that usually require stronger "
        "semantic understanding and are treated as relatively expensive."
    ),
    "structures": (
        "Concrete man-made structure cues that are often visually direct."
    ),
    "vegetation": (
        "Natural vegetation cues that are usually easy to identify."
    ),
    "surface_materials": (
        "Surface and material properties that are visible but still require "
        "moderate annotation effort."
    ),
    "water_weather_light": (
        "Environmental conditions, water/weather, and lighting attributes."
    ),
    "appearance_state": (
        "Abstract appearance/state descriptors such as glossy, rusty, or sterile."
    ),
    "spatial_layout_affect": (
        "Scene geometry, layout, and affective descriptors such as cluttered, "
        "scary, or soothing."
    ),
}

SUN_SCENARIO_GROUP_COSTS = {
    "uniform": {
        "activity_usage": 1,
        "structures": 1,
        "vegetation": 1,
        "surface_materials": 1,
        "water_weather_light": 1,
        "appearance_state": 1,
        "spatial_layout_affect": 1,
    },
    "difficulty_aware": {
        "activity_usage": 4,
        "structures": 2,
        "vegetation": 2,
        "surface_materials": 3,
        "water_weather_light": 3,
        "appearance_state": 4,
        "spatial_layout_affect": 5,
    },
    "hard_difficulty_aware": {
        "activity_usage": 5,
        "structures": 2,
        "vegetation": 2,
        "surface_materials": 3,
        "water_weather_light": 4,
        "appearance_state": 5,
        "spatial_layout_affect": 5,
    },
}

# Legacy repo cost list in cleaned/MyDataset.py has length 102 because it follows
# the full SUN attribute set including "open area". Since "open area" is the
# prediction target in the current task, we remove its cost at index 89.
SUN_LEGACY_FULL_COSTS = [
    4, 3, 3, 4, 2, 3, 3, 5, 4, 2, 3, 4, 5, 6, 3, 2, 2, 3, 3, 4, 3, 4, 3, 3,
    3, 3, 3, 5, 5, 3, 5, 4, 4, 5, 4, 4, 3, 3, 3, 4, 2, 2, 3, 3, 3, 3, 3, 2,
    2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2, 3, 2, 4, 3, 4, 3, 3, 3, 4, 4, 3,
    4, 5, 2, 2, 3, 4, 3, 3, 4, 3, 2, 3, 4, 3, 3, 2, 3, 2, 3, 3, 3, 3, 4, 3,
    3, 4, 4, 4, 3, 4,
]
SUN_OPEN_AREA_INDEX = 89
SUN_LEGACY_COSTS = (
    SUN_LEGACY_FULL_COSTS[:SUN_OPEN_AREA_INDEX]
    + SUN_LEGACY_FULL_COSTS[SUN_OPEN_AREA_INDEX + 1 :]
)

SUN_SCENARIOS = {
    name: build_scenario(
        dataset=DATASET_NAME,
        feature_order=SUN_FEATURE_ORDER,
        feature_groups=SUN_FEATURE_GROUPS,
        group_costs=group_costs,
        group_descriptions=SUN_GROUP_DESCRIPTIONS,
    )
    for name, group_costs in SUN_SCENARIO_GROUP_COSTS.items()
}

SUN_SCENARIOS["legacy_repo_adjusted"] = build_feature_cost_scenario(
    dataset=DATASET_NAME,
    feature_order=SUN_FEATURE_ORDER,
    feature_costs=dict(zip(SUN_FEATURE_ORDER, SUN_LEGACY_COSTS)),
    scenario_name="legacy_repo_adjusted",
    description=(
        "Legacy SUN cost list found in cleaned/MyDataset.py, adjusted by removing "
        "the cost of 'open area' because it is the label in the current task."
    ),
)

