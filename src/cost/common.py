from __future__ import annotations

from typing import Dict, List, Mapping, Sequence


def validate_feature_groups(
    feature_order: Sequence[str],
    feature_groups: Mapping[str, Sequence[str]],
) -> None:
    ordered = list(feature_order)
    known = set(ordered)
    assigned: List[str] = []

    for group_name, features in feature_groups.items():
        for feature in features:
            if feature not in known:
                raise ValueError(
                    f"Unknown feature '{feature}' found in group '{group_name}'."
                )
            assigned.append(feature)

    if len(set(assigned)) != len(assigned):
        duplicates = []
        seen = set()
        for feature in assigned:
            if feature in seen and feature not in duplicates:
                duplicates.append(feature)
            seen.add(feature)
        raise ValueError(f"Duplicated features across groups: {duplicates}")

    missing = [feature for feature in ordered if feature not in set(assigned)]
    if missing:
        raise ValueError(f"Features not assigned to any group: {missing}")


def expand_group_costs(
    feature_groups: Mapping[str, Sequence[str]],
    group_costs: Mapping[str, int],
) -> Dict[str, int]:
    missing_groups = [group for group in feature_groups if group not in group_costs]
    if missing_groups:
        raise ValueError(f"Missing costs for groups: {missing_groups}")

    feature_costs: Dict[str, int] = {}
    for group_name, features in feature_groups.items():
        group_cost = int(group_costs[group_name])
        for feature in features:
            feature_costs[feature] = group_cost
    return feature_costs


def ordered_cost_vector(
    feature_order: Sequence[str],
    feature_costs: Mapping[str, int],
) -> List[int]:
    return [int(feature_costs[feature]) for feature in feature_order]


def build_scenario(
    dataset: str,
    feature_order: Sequence[str],
    feature_groups: Mapping[str, Sequence[str]],
    group_costs: Mapping[str, int],
    group_descriptions: Mapping[str, str],
) -> Dict[str, object]:
    validate_feature_groups(feature_order, feature_groups)
    feature_costs = expand_group_costs(feature_groups, group_costs)

    groups = {}
    for group_name, features in feature_groups.items():
        groups[group_name] = {
            "cost": int(group_costs[group_name]),
            "features": list(features),
            "description": group_descriptions.get(group_name, ""),
        }

    return {
        "dataset": dataset,
        "feature_order": list(feature_order),
        "feature_costs": feature_costs,
        "ordered_costs": ordered_cost_vector(feature_order, feature_costs),
        "group_costs": dict(group_costs),
        "groups": groups,
    }


def build_feature_cost_scenario(
    dataset: str,
    feature_order: Sequence[str],
    feature_costs: Mapping[str, int],
    scenario_name: str,
    description: str = "",
) -> Dict[str, object]:
    missing = [feature for feature in feature_order if feature not in feature_costs]
    if missing:
        raise ValueError(
            f"Missing explicit feature costs for scenario '{scenario_name}': {missing}"
        )

    return {
        "dataset": dataset,
        "feature_order": list(feature_order),
        "feature_costs": dict(feature_costs),
        "ordered_costs": ordered_cost_vector(feature_order, feature_costs),
        "group_costs": {},
        "groups": {},
        "scenario_name": scenario_name,
        "description": description,
    }
