from __future__ import annotations

import torch
import torch.nn.functional as F


def resolve_max_steps(num_selection: int, num_feature: int, table_dim: int) -> int:
    """Resolve the shared horizon without imposing a fixed four-step cap."""
    if num_feature > 0:
        return min(num_selection, num_feature, table_dim)
    return min(num_selection, table_dim)


def materialize_selected_token(
    selection: torch.Tensor,
    raw_tokens: torch.Tensor,
    prototypes: torch.Tensor,
) -> torch.Tensor:
    """Use the queried value in the forward pass and prototypes in the ST path."""
    hard_selection = selection.detach()
    value_token = torch.sum(hard_selection.unsqueeze(-1) * raw_tokens, dim=1)
    prototype_bank = prototypes.to(raw_tokens.device, dtype=raw_tokens.dtype)
    proto_grad = torch.sum(
        selection.unsqueeze(-1) * prototype_bank.unsqueeze(0), dim=1
    )
    proto_forward = torch.sum(
        hard_selection.unsqueeze(-1) * prototype_bank.unsqueeze(0), dim=1
    )
    return value_token + proto_grad - proto_forward


def expected_action_cost(
    action_logits: torch.Tensor,
    action_costs: torch.Tensor,
    active_rows: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Expected cost over masked attributes and a possible zero-cost STOP."""
    finite = torch.isfinite(action_logits)
    safe_logits = action_logits.masked_fill(~finite, -30.0)
    probabilities = F.softmax(safe_logits, dim=-1) * finite.to(action_logits.dtype)
    probabilities = probabilities / probabilities.sum(
        dim=1, keepdim=True
    ).clamp_min(eps)
    return (
        (probabilities * action_costs.unsqueeze(0)).sum(dim=1)
        * active_rows.to(action_logits.dtype)
    )
