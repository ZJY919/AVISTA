import json
from pathlib import Path

import torch

from src.cost import DATASET_COSTS
from src.protocol import expected_action_cost, materialize_selected_token, resolve_max_steps


def test_horizon_defaults_to_all_candidate_attributes():
    assert resolve_max_steps(num_selection=100, num_feature=0, table_dim=13) == 13
    assert resolve_max_steps(num_selection=100, num_feature=5, table_dim=13) == 5


def test_selected_value_forward_and_value_free_selector_gradient():
    logits = torch.tensor([[0.2, 1.1, -0.4]], requires_grad=True)
    selection = torch.nn.functional.gumbel_softmax(logits, tau=1.0, hard=True)
    raw_tokens = torch.tensor(
        [[[1.0, 2.0], [4.0, 5.0], [8.0, 9.0]]],
        requires_grad=True,
    )
    prototypes = torch.tensor([[0.5, 0.7], [1.2, 1.4], [2.0, 2.2]])

    token = materialize_selected_token(selection, raw_tokens, prototypes)
    chosen = selection.detach().argmax(dim=1)
    expected = raw_tokens.detach()[torch.arange(1), chosen]
    assert torch.allclose(token.detach(), expected)

    token.sum().backward()
    selected_mask = selection.detach().unsqueeze(-1).expand_as(raw_tokens).bool()
    assert torch.all(raw_tokens.grad[~selected_mask] == 0)
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_st_cost_has_hard_forward_value_and_soft_gradient():
    logits = torch.tensor([[0.3, 1.2, -0.1]], requires_grad=True)
    selection = torch.nn.functional.gumbel_softmax(logits, tau=1.0, hard=True)
    costs = torch.tensor([1.0, 2.0, 4.0])
    st_cost = selection @ costs
    hard_cost = costs[selection.detach().argmax(dim=1)]
    assert torch.allclose(st_cost.detach(), hard_cost)
    st_cost.sum().backward()
    assert logits.grad is not None and logits.grad.abs().sum() > 0


def test_stop_is_zero_cost_and_competes_with_attributes():
    logits = torch.tensor([[0.4, 0.2, 0.8]], requires_grad=True)
    active = torch.tensor([True])
    costs = torch.tensor([1.0, 3.0, 0.0])
    cost = expected_action_cost(logits, costs, active, eps=1e-6)
    manual = (torch.softmax(logits, dim=-1) * costs.unsqueeze(0)).sum(dim=1)
    assert torch.allclose(cost, manual)


def test_paper_cost_vectors_match_protocol_metadata():
    protocol_path = Path(__file__).parents[1] / "configs" / "paper_protocols.json"
    protocols = json.loads(protocol_path.read_text(encoding="utf-8"))["datasets"]
    for dataset, metadata in protocols.items():
        scenario = DATASET_COSTS[dataset][metadata["cost_scenario"]]
        costs = scenario["ordered_costs"]
        assert len(costs) == metadata["attributes"]
        assert sum(costs) == metadata["total_cost"]
