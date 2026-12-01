from __future__ import annotations

from .adoption import ADOPTION_FEATURE_ORDER, ADOPTION_SCENARIOS
from .avito import AVITO_FEATURE_ORDER, AVITO_SCENARIOS
from .celeba import CELEBA_FEATURE_ORDER, CELEBA_SCENARIOS
from .cxr8_meta import CXR8_META_FEATURE_ORDER, CXR8_META_SCENARIOS
from .dvm import DVM_FEATURE_ORDER, DVM_SCENARIOS
from .paw import PAW_FEATURE_ORDER, PAW_SCENARIOS
from .sun import SUN_FEATURE_ORDER, SUN_SCENARIOS


DATASET_COSTS = {
    "DVM": DVM_SCENARIOS,
    "Adoption": ADOPTION_SCENARIOS,
    "SUN": SUN_SCENARIOS,
    "CelebA": CELEBA_SCENARIOS,
    "Avito": AVITO_SCENARIOS,
    "Paw": PAW_SCENARIOS,
    "CXR8Meta": CXR8_META_SCENARIOS,
}


def get_cost_spec(dataset: str, scenario: str = "source_aware"):
    return DATASET_COSTS[dataset][scenario]


__all__ = [
    "ADOPTION_FEATURE_ORDER",
    "ADOPTION_SCENARIOS",
    "AVITO_FEATURE_ORDER",
    "AVITO_SCENARIOS",
    "CELEBA_FEATURE_ORDER",
    "CELEBA_SCENARIOS",
    "CXR8_META_FEATURE_ORDER",
    "CXR8_META_SCENARIOS",
    "DATASET_COSTS",
    "DVM_FEATURE_ORDER",
    "DVM_SCENARIOS",
    "get_cost_spec",
    "PAW_FEATURE_ORDER",
    "PAW_SCENARIOS",
    "SUN_FEATURE_ORDER",
    "SUN_SCENARIOS",
]
