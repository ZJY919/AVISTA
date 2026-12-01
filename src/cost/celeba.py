from __future__ import annotations

from .common import build_scenario


DATASET_NAME = "CelebA"

# Matches CelebAConCatImageDataset in cleaned/data/all_dataset.py.
# CelebA predicts "Attractive"; the tabular side contains the remaining
# binary facial attributes in the same order as the dataset loader.
CELEBA_FEATURE_ORDER = [
    "5_o_Clock_Shadow",
    "Arched_Eyebrows",
    "Bags_Under_Eyes",
    "Bald",
    "Bangs",
    "Big_Lips",
    "Big_Nose",
    "Black_Hair",
    "Blond_Hair",
    "Blurry",
    "Brown_Hair",
    "Bushy_Eyebrows",
    "Chubby",
    "Double_Chin",
    "Eyeglasses",
    "Goatee",
    "Gray_Hair",
    "Heavy_Makeup",
    "High_Cheekbones",
    "Male",
    "Mouth_Slightly_Open",
    "Mustache",
    "Narrow_Eyes",
    "No_Beard",
    "Oval_Face",
    "Pale_Skin",
    "Pointy_Nose",
    "Receding_Hairline",
    "Rosy_Cheeks",
    "Sideburns",
    "Smiling",
    "Straight_Hair",
    "Wavy_Hair",
    "Wearing_Earrings",
    "Wearing_Hat",
    "Wearing_Lipstick",
    "Wearing_Necklace",
    "Wearing_Necktie",
    "Young",
]

CELEBA_FEATURE_GROUPS = {
    "coarse_visible_attributes": [
        "Bald",
        "Bangs",
        "Black_Hair",
        "Blond_Hair",
        "Blurry",
        "Brown_Hair",
        "Eyeglasses",
        "Gray_Hair",
        "Male",
        "Mouth_Slightly_Open",
        "Smiling",
        "Straight_Hair",
        "Wavy_Hair",
        "Wearing_Hat",
        "Young",
    ],
    "facial_hair_and_accessories": [
        "5_o_Clock_Shadow",
        "Goatee",
        "Mustache",
        "No_Beard",
        "Receding_Hairline",
        "Sideburns",
        "Wearing_Earrings",
        "Wearing_Necklace",
        "Wearing_Necktie",
    ],
    "makeup_related": [
        "Heavy_Makeup",
        "Wearing_Lipstick",
    ],
    "fine_facial_geometry": [
        "Arched_Eyebrows",
        "Bags_Under_Eyes",
        "Big_Lips",
        "Big_Nose",
        "Bushy_Eyebrows",
        "Chubby",
        "Double_Chin",
        "High_Cheekbones",
        "Narrow_Eyes",
        "Oval_Face",
        "Pale_Skin",
        "Pointy_Nose",
        "Rosy_Cheeks",
    ],
}

CELEBA_GROUP_DESCRIPTIONS = {
    "coarse_visible_attributes": (
        "Obvious global or image-quality attributes that can be acquired from a "
        "quick visual pass."
    ),
    "facial_hair_and_accessories": (
        "Localized but still visually concrete attributes; they require a more "
        "targeted check than coarse attributes."
    ),
    "makeup_related": (
        "Appearance attributes tied to grooming or cosmetics, treated as a "
        "moderate-cost annotation source."
    ),
    "fine_facial_geometry": (
        "Subtle facial-shape or local texture attributes that require more "
        "careful human or model inspection."
    ),
}

CELEBA_SCENARIO_GROUP_COSTS = {
    "uniform": {
        "coarse_visible_attributes": 1,
        "facial_hair_and_accessories": 1,
        "makeup_related": 1,
        "fine_facial_geometry": 1,
    },
    "difficulty_aware": {
        "coarse_visible_attributes": 1,
        "facial_hair_and_accessories": 2,
        "makeup_related": 2,
        "fine_facial_geometry": 3,
    },
    "strict_difficulty_aware": {
        "coarse_visible_attributes": 1,
        "facial_hair_and_accessories": 3,
        "makeup_related": 3,
        "fine_facial_geometry": 4,
    },
}

CELEBA_SCENARIOS = {
    name: build_scenario(
        dataset=DATASET_NAME,
        feature_order=CELEBA_FEATURE_ORDER,
        feature_groups=CELEBA_FEATURE_GROUPS,
        group_costs=group_costs,
        group_descriptions=CELEBA_GROUP_DESCRIPTIONS,
    )
    for name, group_costs in CELEBA_SCENARIO_GROUP_COSTS.items()
}
