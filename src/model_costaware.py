import json
import math
from typing import List, Optional, Tuple

import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from torch import nn
from torchmetrics import Accuracy

from .cost import DATASET_COSTS
from .model_backbone import FTT
from .model_backbone import ImageClassifier as BaseImageClassifier
from .model_backbone import ImageModelWithRTDL as BaseImageModelWithRTDL
from .protocol import expected_action_cost


def _resolve_cost_vector(dataset: str, scenario: str, table_dim: int) -> List[float]:
    scenarios = DATASET_COSTS.get(dataset)
    if scenarios is None:
        return [1.0] * table_dim
    if scenario not in scenarios:
        available = ", ".join(sorted(scenarios))
        raise ValueError(f"Unknown cost scenario '{scenario}' for {dataset}. Available: {available}")

    costs = [float(value) for value in scenarios[scenario]["ordered_costs"]]
    if len(costs) != table_dim:
        raise ValueError(
            f"Cost vector length mismatch for {dataset}/{scenario}: "
            f"got {len(costs)}, expected {table_dim}."
        )
    return costs


def _load_cost_vector(path: str, table_dim: int) -> List[float]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if isinstance(payload, dict):
        if "ordered_costs" in payload:
            values = payload["ordered_costs"]
        elif "costs" in payload:
            values = payload["costs"]
        else:
            raise ValueError(
                f"Custom cost vector file {path} must contain 'ordered_costs' or 'costs'."
            )
    else:
        values = payload

    costs = [float(value) for value in values]
    if len(costs) != table_dim:
        raise ValueError(
            f"Custom cost vector length mismatch for {path}: "
            f"got {len(costs)}, expected {table_dim}."
        )
    if any(value <= 0 for value in costs):
        raise ValueError(f"Custom cost vector {path} contains non-positive costs.")
    return costs


def _auto_budget(cost_vector: torch.Tensor, max_steps: int, scale: float) -> float:
    if max_steps <= 0:
        return 0.0
    min_feasible = float(cost_vector.min().item() * max_steps)
    relaxed_mean = float(cost_vector.float().mean().item() * max_steps * scale)
    all_features = float(cost_vector.sum().item())
    return min(max(relaxed_mean, min_feasible), all_features)


class MaskedStateMLP(nn.Module):
    """MLP over [image embedding, selected tabular tokens, acquisition mask]."""

    def __init__(self, image_dim: int, token_dim: int, table_dim: int, hidden_dim: int, out_dim: int, dropout: float):
        super().__init__()
        input_dim = image_dim + table_dim * token_dim + table_dim
        self.table_dim = table_dim
        self.token_dim = token_dim
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def build_state(self, image_features: torch.Tensor, raw_tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        masked_tokens = raw_tokens * mask.unsqueeze(-1)
        flat_tokens = masked_tokens.reshape(masked_tokens.size(0), self.table_dim * self.token_dim)
        return torch.cat((image_features, flat_tokens, mask), dim=-1)

    def forward(self, image_features: torch.Tensor, raw_tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.net(self.build_state(image_features, raw_tokens, mask))


class ICDiFAPolicyMLP(nn.Module):
    """DiFA-style differentiable policy with value-masked acquired-token state."""

    def __init__(self, image_dim: int, token_dim: int, table_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        input_dim = image_dim + table_dim * token_dim + table_dim + table_dim + 1
        self.table_dim = table_dim
        self.token_dim = token_dim
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, table_dim),
        )

    def forward(
        self,
        image_features: torch.Tensor,
        raw_tokens: torch.Tensor,
        mask: torch.Tensor,
        cost_vector: torch.Tensor,
        cumulative_cost: torch.Tensor,
        budget: float,
        eps: float,
    ) -> torch.Tensor:
        masked_tokens = raw_tokens * mask.unsqueeze(-1)
        flat_tokens = masked_tokens.reshape(masked_tokens.size(0), self.table_dim * self.token_dim)
        costs = cost_vector.to(image_features.device, dtype=image_features.dtype)
        normalized_costs = costs / costs.mean().clamp_min(eps)
        cost_features = normalized_costs.unsqueeze(0).expand(image_features.size(0), -1)
        budget_tensor = cumulative_cost.new_tensor(float(budget))
        remaining_budget = (budget_tensor - cumulative_cost).clamp_min(0.0)
        remaining_budget = (remaining_budget / costs.sum().clamp_min(eps)).unsqueeze(-1)
        state = torch.cat((image_features, flat_tokens, mask, cost_features, remaining_budget), dim=-1)
        return self.net(state)


class ImageCondDQNPolicyMLP(nn.Module):
    """DQN-style AFA policy over attributes plus a STOP action.

    The state follows the query-before-value protocol: only acquired value tokens
    are visible, while unqueried token slots are zero-masked.
    """

    def __init__(self, image_dim: int, token_dim: int, table_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        input_dim = image_dim + table_dim * token_dim + table_dim + table_dim + 1
        self.table_dim = table_dim
        self.token_dim = token_dim
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, table_dim + 1),
        )

    def forward(
        self,
        image_state: torch.Tensor,
        raw_tokens: torch.Tensor,
        mask: torch.Tensor,
        cost_vector: torch.Tensor,
        cumulative_cost: torch.Tensor,
        budget: float,
        eps: float,
    ) -> torch.Tensor:
        masked_tokens = raw_tokens * mask.unsqueeze(-1)
        flat_tokens = masked_tokens.reshape(masked_tokens.size(0), self.table_dim * self.token_dim)
        costs = cost_vector.to(image_state.device, dtype=image_state.dtype)
        normalized_costs = costs / costs.mean().clamp_min(eps)
        cost_features = normalized_costs.unsqueeze(0).expand(image_state.size(0), -1)
        budget_tensor = cumulative_cost.new_tensor(float(budget))
        remaining_budget = (budget_tensor - cumulative_cost).clamp_min(0.0)
        remaining_budget = (remaining_budget / costs.sum().clamp_min(eps)).unsqueeze(-1)
        state = torch.cat((image_state, flat_tokens, mask, cost_features, remaining_budget), dim=-1)
        return self.net(state)


class CostAwareImageClassifier(BaseImageClassifier):
    """ST-Gumbel sequential selector with explicit budgeted acquisition costs."""

    def __init__(
        self,
        device,
        in_dims: int = 2048,
        model_name: str = "resnet",
        num_classes: int = 2,
        n_num_features: int = 0,
        cat_cardinalities: Optional[List[int]] = None,
        ftt=None,
        args=None,
    ):
        super().__init__(
            device=device,
            in_dims=in_dims,
            model_name=model_name,
            num_classes=num_classes,
            n_num_features=n_num_features,
            cat_cardinalities=cat_cardinalities,
            ftt=ftt,
            args=args,
        )
        cost_vector_path = getattr(args, "cost_vector_path", "")
        if cost_vector_path:
            raw_costs = _load_cost_vector(cost_vector_path, self.table_dim)
        else:
            raw_costs = _resolve_cost_vector(args.dataset, args.cost_scenario, self.table_dim)
        costs = torch.tensor(raw_costs, dtype=torch.float32)
        self.register_buffer("cost_vector", costs)
        self.cost_score_lambda = float(args.cost_score_lambda)
        self.cost_score_mode = args.cost_score_mode
        self.cost_eps = float(args.cost_eps)
        self.selection_policy = getattr(args, "selection_policy", "learned")
        self.gdfs_input_dropout = float(getattr(args, "gdfs_dropout", 0.1))
        self.gdfs_hidden_dim = int(getattr(args, "gdfs_hidden_dim", 512))
        self.epsilon_stop = float(getattr(args, "epsilon_stop", 0.0))
        # Ours treats STOP as an explicit zero-cost action whose reference
        # logit is calibrated on validation data.
        self.disable_stop_action = bool(getattr(args, "disable_stop_action", False))
        self.disable_sequential_rescore = bool(getattr(args, "disable_sequential_rescore", False))
        self.apply_epsilon_stop_during_train = bool(
            getattr(args, "apply_epsilon_stop_during_train", False)
        )
        self.uncertainty_stop_threshold = float(getattr(args, "uncertainty_stop_threshold", 0.5))
        self.dqn_cost_lambda = float(getattr(args, "dqn_cost_lambda", 0.05))
        self.dqn_loss_lambda = float(getattr(args, "dqn_loss_lambda", 0.1))
        self.no_progressive_fusion = self.selection_policy == "no_progressive_fusion"
        baseline_scores = getattr(args, "baseline_feature_scores", None)
        if self.selection_policy in {"lgb_importance", "value_per_cost", "uncertainty_gated_fixedrank"} and baseline_scores is None:
            raise ValueError(
                "selection_policy='lgb_importance', 'value_per_cost', or "
                "'uncertainty_gated_fixedrank' requires "
                "args.baseline_feature_scores."
            )
        if baseline_scores is None:
            baseline_scores = [0.0] * self.table_dim
        if len(baseline_scores) != self.table_dim:
            raise ValueError(
                f"Baseline feature score length mismatch: got {len(baseline_scores)}, "
                f"expected {self.table_dim}."
            )
        self.register_buffer("baseline_feature_scores", torch.tensor(baseline_scores, dtype=torch.float32))
        if args.cost_budget > 0:
            self.cost_budget = float(args.cost_budget)
        else:
            self.cost_budget = _auto_budget(costs, self._max_steps(), float(args.cost_budget_scale))

        if self.selection_policy == "no_image_conditioned_scoring":
            self.global_selection_scores = nn.Parameter(torch.zeros(self.table_dim))

        if self.selection_policy == "gdfs_image":
            self.gdfs_policy = MaskedStateMLP(
                image_dim=self.in_dims,
                token_dim=self.d_token,
                table_dim=self.table_dim,
                hidden_dim=self.gdfs_hidden_dim,
                out_dim=self.table_dim,
                dropout=self.gdfs_input_dropout,
            ).to(self.runtime_device)
            self.gdfs_predictor = MaskedStateMLP(
                image_dim=self.in_dims,
                token_dim=self.d_token,
                table_dim=self.table_dim,
                hidden_dim=self.gdfs_hidden_dim,
                out_dim=self.out_dim,
                dropout=self.gdfs_input_dropout,
            ).to(self.runtime_device)
        if self.selection_policy == "ic_difa":
            self.ic_difa_policy = ICDiFAPolicyMLP(
                image_dim=self.in_dims,
                token_dim=self.d_token,
                table_dim=self.table_dim,
                hidden_dim=self.gdfs_hidden_dim,
                dropout=self.gdfs_input_dropout,
            ).to(self.runtime_device)
        if self.selection_policy == "imagecond_dqn_afa":
            self.dqn_policy = ImageCondDQNPolicyMLP(
                image_dim=self.in_dims,
                token_dim=self.d_token,
                table_dim=self.table_dim,
                hidden_dim=self.gdfs_hidden_dim,
                dropout=self.gdfs_input_dropout,
            ).to(self.runtime_device)

    def _cost_adjusted_scores(self, centered_scores: torch.Tensor) -> torch.Tensor:
        costs = self.cost_vector.to(centered_scores.device)
        normalized_costs = costs / costs.mean().clamp_min(self.cost_eps)
        if self.cost_score_mode == "none":
            return centered_scores
        if self.cost_score_mode == "ratio":
            return centered_scores / (normalized_costs.unsqueeze(0) + self.cost_eps)
        if self.cost_score_mode == "subtract":
            return centered_scores - self.cost_score_lambda * normalized_costs.unsqueeze(0)
        raise ValueError(f"Unsupported cost_score_mode: {self.cost_score_mode}")

    def _prepare_cost_selection_logits(
        self,
        utility_scores: torch.Tensor,
        acquisition_indicator: torch.Tensor,
        hard_mask: torch.Tensor,
        cumulative_cost: torch.Tensor,
        selection_mode: str,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        costs = self.cost_vector.to(utility_scores.device)
        remaining_budget = self.cost_budget - cumulative_cost
        affordable = costs.unsqueeze(0) <= (remaining_budget.unsqueeze(1) + self.cost_eps)
        available = (hard_mask <= 0) & affordable

        masked_scores = utility_scores.masked_fill(~available, float("-inf"))

        use_epsilon_stop = selection_mode != "st_gumbel" or self.apply_epsilon_stop_during_train
        if use_epsilon_stop:
            best_scores = masked_scores.max(dim=1).values
            active_rows = torch.isfinite(best_scores) & (best_scores > self.epsilon_stop)
            selection_logits = masked_scores.masked_fill(~available, float("-inf"))
            if (~active_rows).any():
                selection_logits[~active_rows] = float("-inf")
            return selection_logits, active_rows

        masked_indicator = acquisition_indicator.masked_fill(~available, float("-inf"))
        selection_logits = masked_indicator.masked_fill(masked_indicator <= 0, float("-inf"))
        active_rows = ~torch.isinf(selection_logits).all(dim=1)

        if (~active_rows).any():
            fallback_rows = ~active_rows
            fallback_logits = masked_scores[fallback_rows]
            selection_logits[fallback_rows] = fallback_logits
            active_rows = ~torch.isinf(selection_logits).all(dim=1)

        return selection_logits, active_rows

    def _available_under_budget(self, hard_mask: torch.Tensor, cumulative_cost: torch.Tensor) -> torch.Tensor:
        costs = self.cost_vector.to(hard_mask.device)
        remaining_budget = self.cost_budget - cumulative_cost
        affordable = costs.unsqueeze(0) <= (remaining_budget.unsqueeze(1) + self.cost_eps)
        return (hard_mask <= 0) & affordable

    def _prepare_difa_selection_logits(
        self,
        policy_logits: torch.Tensor,
        hard_mask: torch.Tensor,
        cumulative_cost: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        available = self._available_under_budget(hard_mask, cumulative_cost)
        selection_logits = policy_logits.masked_fill(~available, float("-inf"))
        active_rows = ~torch.isinf(selection_logits).all(dim=1)
        return selection_logits, active_rows

    def _baseline_selection_logits(
        self,
        available: torch.Tensor,
        policy: str,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if policy == "random":
            selection_logits = torch.rand(available.shape, device=available.device, dtype=torch.float32)
        elif policy == "lgb_importance":
            scores = self.baseline_feature_scores.to(available.device)
            selection_logits = scores.unsqueeze(0).expand_as(available).clone()
        elif policy in {"value_per_cost", "uncertainty_gated_fixedrank"}:
            scores = self.baseline_feature_scores.to(available.device)
            costs = self.cost_vector.to(available.device).clamp_min(self.cost_eps)
            value_per_cost = scores / costs
            selection_logits = value_per_cost.unsqueeze(0).expand_as(available).clone()
        else:
            raise ValueError(f"Unsupported baseline selection policy: {policy}")

        selection_logits = selection_logits.masked_fill(~available, float("-inf"))
        active_rows = ~torch.isinf(selection_logits).all(dim=1)
        return selection_logits, active_rows

    def _soft_expected_step_cost(
        self,
        selection_logits: torch.Tensor,
        active_rows: torch.Tensor,
    ) -> torch.Tensor:
        """Differentiable expected cost of the current policy distribution.

        This is used only for relaxed budget regularization. Hard feasibility
        and reported costs still follow the executed one-hot action path.
        """
        if selection_logits.size(1) == self.table_dim + 1:
            stop_cost = self.cost_vector.new_zeros(1)
            costs = torch.cat((self.cost_vector.to(selection_logits.device), stop_cost.to(selection_logits.device)))
        else:
            costs = self.cost_vector.to(selection_logits.device)
        return expected_action_cost(
            selection_logits,
            costs,
            active_rows,
            self.cost_eps,
        )

    def _learned_stop_selection(
        self,
        image_features: torch.Tensor,
        current_state: torch.Tensor,
        prototypes: torch.Tensor,
        hard_mask: torch.Tensor,
        cumulative_cost: torch.Tensor,
        selection_mode: str,
        terminated: torch.Tensor,
        fixed_utility_scores: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select an affordable attribute or an explicit zero-cost STOP action."""
        if fixed_utility_scores is None:
            scoring_state = image_features if self.no_progressive_fusion else current_state
            centered_scores, _ = self.selector(scoring_state, prototypes)
            utility_scores = self._cost_adjusted_scores(centered_scores)
        else:
            utility_scores = fixed_utility_scores
        available = self._available_under_budget(hard_mask, cumulative_cost)
        available = available & (~terminated).unsqueeze(1)
        attribute_logits = utility_scores.masked_fill(~available, float("-inf"))

        stop_logit = utility_scores.new_full(
            (utility_scores.size(0), 1),
            self.epsilon_stop,
        )
        if self.disable_stop_action:
            # The no-STOP ablation can terminate only when no attribute is
            # affordable/available or when the common horizon is reached.
            stop_logit = stop_logit.masked_fill(available.any(dim=1, keepdim=True), float("-inf"))
        action_logits = torch.cat((attribute_logits, stop_logit), dim=1)
        action_rows = ~terminated
        action = self._sample_selection(action_logits, action_rows, selection_mode)
        soft_step_cost = self._soft_expected_step_cost(action_logits, action_rows)

        # The attribute slice remains an ST tensor. Its forward value is zero
        # when STOP is selected, while its soft backward path still compares
        # STOP with the candidate attribute actions.
        selection = action[:, : self.table_dim]
        stop_selected = (action[:, self.table_dim].detach() > 0) & action_rows
        active_rows = (selection.detach().sum(dim=1) > 0) & action_rows & (~stop_selected)
        indicator = F.relu(utility_scores).masked_fill(~available, 0.0)
        return selection, indicator, active_rows, stop_selected, soft_step_cost

    def _normalized_prediction_entropy(
        self,
        current_state: torch.Tensor,
        acquired_token_sum: torch.Tensor,
    ) -> torch.Tensor:
        if self.out_dim <= 1:
            return current_state.new_ones(current_state.size(0))

        _, logits, _ = self._merge_prediction(current_state, acquired_token_sum)
        probs = F.softmax(logits, dim=-1).clamp_min(self.cost_eps)
        entropy = -(probs * probs.log()).sum(dim=-1)
        return entropy / math.log(float(self.out_dim))

    def _uncertainty_gated_fixedrank_selection(
        self,
        current_state: torch.Tensor,
        acquired_token_sum: torch.Tensor,
        hard_mask: torch.Tensor,
        cumulative_cost: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        available = self._available_under_budget(hard_mask, cumulative_cost)
        entropy = self._normalized_prediction_entropy(current_state, acquired_token_sum)
        uncertain = entropy > self.uncertainty_stop_threshold
        gated_available = available & uncertain.unsqueeze(1)
        selection_logits, active_rows = self._baseline_selection_logits(
            gated_available,
            "uncertainty_gated_fixedrank",
        )
        soft_step_cost = self._soft_expected_step_cost(selection_logits, active_rows)
        selection = self._sample_selection(selection_logits, active_rows, "argmax")
        indicator = gated_available.to(current_state.dtype)
        return selection, indicator, active_rows, soft_step_cost

    def _imagecond_dqn_selection(
        self,
        current_state: torch.Tensor,
        raw_tokens: torch.Tensor,
        hard_mask: torch.Tensor,
        cumulative_cost: torch.Tensor,
        terminated: torch.Tensor,
        selection_mode: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q_values = self.dqn_policy(
            image_state=current_state,
            raw_tokens=raw_tokens,
            mask=hard_mask,
            cost_vector=self.cost_vector,
            cumulative_cost=cumulative_cost,
            budget=self.cost_budget,
            eps=self.cost_eps,
        )
        available = self._available_under_budget(hard_mask, cumulative_cost) & (~terminated).unsqueeze(1)
        attr_q = q_values[:, : self.table_dim].masked_fill(~available, float("-inf"))
        stop_q = q_values[:, self.table_dim : self.table_dim + 1]
        action_logits = torch.cat((attr_q, stop_q), dim=1)
        action_rows = ~terminated
        action_onehot = self._sample_selection(action_logits, action_rows, selection_mode)
        soft_step_cost = self._soft_expected_step_cost(action_logits, action_rows)
        selection = action_onehot[:, : self.table_dim]
        stop_selected = (action_onehot[:, self.table_dim] > 0).to(torch.bool) & action_rows
        no_affordable = (~available.any(dim=1)) & action_rows
        stop_selected = stop_selected | no_affordable
        active_rows = (selection.sum(dim=1) > 0) & action_rows & (~stop_selected)
        selection = selection * active_rows.to(selection.dtype).unsqueeze(1)
        selected_q = (action_onehot * q_values).sum(dim=1)
        selected_cost = torch.matmul(selection, self.cost_vector.to(selection.device))
        action_valid = action_rows.to(selection.dtype)
        indicator = torch.sigmoid(attr_q.masked_fill(~torch.isfinite(attr_q), -30.0))
        return selection, indicator, active_rows, stop_selected, selected_q, selected_cost, action_valid, soft_step_cost

    def _select_next_attribute(
        self,
        image_features: torch.Tensor,
        current_state: torch.Tensor,
        raw_tokens: torch.Tensor,
        prototypes: torch.Tensor,
        hard_mask: torch.Tensor,
        cumulative_cost: torch.Tensor,
        selection_mode: str,
        terminated: Optional[torch.Tensor] = None,
        fixed_utility_scores: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.selection_policy in {"learned", "no_progressive_fusion"}:
            if terminated is None:
                terminated = torch.zeros(current_state.size(0), device=current_state.device, dtype=torch.bool)
            return self._learned_stop_selection(
                image_features=image_features,
                current_state=current_state,
                prototypes=prototypes,
                hard_mask=hard_mask,
                cumulative_cost=cumulative_cost,
                selection_mode=selection_mode,
                terminated=terminated,
                fixed_utility_scores=fixed_utility_scores,
            )

        no_stop = torch.zeros(current_state.size(0), device=current_state.device, dtype=torch.bool)

        if self.selection_policy == "no_image_conditioned_scoring":
            centered_scores = self.global_selection_scores.unsqueeze(0).expand(current_state.size(0), -1)
            utility_scores = self._cost_adjusted_scores(centered_scores)
            acquisition_indicator = F.relu(utility_scores)
            selection_logits, active_rows = self._prepare_cost_selection_logits(
                utility_scores=utility_scores,
                acquisition_indicator=acquisition_indicator,
                hard_mask=hard_mask,
                cumulative_cost=cumulative_cost,
                selection_mode=selection_mode,
            )
            soft_step_cost = self._soft_expected_step_cost(selection_logits, active_rows)
            selection = self._sample_selection(selection_logits, active_rows, selection_mode)
            return selection, acquisition_indicator, active_rows, no_stop, soft_step_cost

        if self.selection_policy == "ic_difa":
            policy_logits = self.ic_difa_policy(
                image_features=image_features,
                raw_tokens=raw_tokens,
                mask=hard_mask,
                cost_vector=self.cost_vector,
                cumulative_cost=cumulative_cost,
                budget=self.cost_budget,
                eps=self.cost_eps,
            )
            selection_logits, active_rows = self._prepare_difa_selection_logits(
                policy_logits=policy_logits,
                hard_mask=hard_mask,
                cumulative_cost=cumulative_cost,
            )
            soft_step_cost = self._soft_expected_step_cost(selection_logits, active_rows)
            selection = self._sample_selection(selection_logits, active_rows, selection_mode)
            available = self._available_under_budget(hard_mask, cumulative_cost)
            acquisition_indicator = torch.sigmoid(policy_logits).masked_fill(~available, 0.0)
            return selection, acquisition_indicator, active_rows, no_stop, soft_step_cost

        if self.selection_policy == "gdfs_image":
            centered_scores = self.gdfs_policy(image_features, raw_tokens, hard_mask)
            utility_scores = self._cost_adjusted_scores(centered_scores)
            acquisition_indicator = F.relu(utility_scores)
            selection_logits, active_rows = self._prepare_cost_selection_logits(
                utility_scores=utility_scores,
                acquisition_indicator=acquisition_indicator,
                hard_mask=hard_mask,
                cumulative_cost=cumulative_cost,
                selection_mode=selection_mode,
            )
            soft_step_cost = self._soft_expected_step_cost(selection_logits, active_rows)
            selection = self._sample_selection(selection_logits, active_rows, selection_mode)
            return selection, acquisition_indicator, active_rows, no_stop, soft_step_cost

        if self.selection_policy == "imagecond_dqn_afa":
            if terminated is None:
                terminated = torch.zeros(current_state.size(0), device=current_state.device, dtype=torch.bool)
            selection, indicator, active_rows, _, _, _, _, soft_step_cost = self._imagecond_dqn_selection(
                current_state=current_state,
                raw_tokens=raw_tokens,
                hard_mask=hard_mask,
                cumulative_cost=cumulative_cost,
                terminated=terminated,
                selection_mode=selection_mode,
            )
            return selection, indicator, active_rows, no_stop, soft_step_cost

        available = self._available_under_budget(hard_mask, cumulative_cost)
        selection_logits, active_rows = self._baseline_selection_logits(available, self.selection_policy)
        soft_step_cost = self._soft_expected_step_cost(selection_logits, active_rows)
        selection = self._sample_selection(selection_logits, active_rows, "argmax")
        indicator = available.to(current_state.dtype)
        return selection, indicator, active_rows, no_stop, soft_step_cost

    def _gdfs_merge_prediction(
        self,
        current_state: torch.Tensor,
        raw_tokens: torch.Tensor,
        hard_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gdfs_state = self.gdfs_predictor.build_state(current_state, raw_tokens, hard_mask)
        fused_logits = self.gdfs_predictor.net(gdfs_state)
        fused_image = current_state
        return gdfs_state, fused_logits, fused_image

    def sequential_fusion(self, img, tab_con, tab_cat, selection_mode="argmax"):
        image_features = self.backbone(img)
        raw_tokens = self.tab_model.tokenize(tab_con, tab_cat)
        contextual_tokens, tab_out = self.tab_model.encode_tokens(raw_tokens)
        prototypes = self.tab_model.get_feature_embedding().to(img.device)

        batch_size = image_features.size(0)
        hard_mask = torch.zeros((batch_size, self.table_dim), device=img.device)
        acquired_token_sum = torch.zeros((batch_size, self.d_token), device=img.device)
        cumulative_cost = torch.zeros(batch_size, device=img.device)

        selection_history: List[torch.Tensor] = []
        selected_token_history: List[torch.Tensor] = []
        selected_cost_history: List[torch.Tensor] = []
        soft_step_cost_history: List[torch.Tensor] = []
        image_state_history: List[torch.Tensor] = []
        indicator_history: List[torch.Tensor] = []
        dqn_q_history: List[torch.Tensor] = []
        dqn_cost_history: List[torch.Tensor] = []
        dqn_valid_history: List[torch.Tensor] = []

        current_state = image_features
        terminated = torch.zeros(batch_size, device=img.device, dtype=torch.bool)
        fixed_utility_scores = None
        if self.disable_sequential_rescore and self.selection_policy == "learned":
            initial_scores, _ = self.selector(image_features, prototypes)
            fixed_utility_scores = self._cost_adjusted_scores(initial_scores)
        for _ in range(self._max_steps()):
            if self.selection_policy == "uncertainty_gated_fixedrank":
                selection, acquisition_indicator, active_rows, soft_step_cost = self._uncertainty_gated_fixedrank_selection(
                    current_state=current_state,
                    acquired_token_sum=acquired_token_sum,
                    hard_mask=hard_mask,
                    cumulative_cost=cumulative_cost,
                )
            elif self.selection_policy == "imagecond_dqn_afa":
                (
                    selection,
                    acquisition_indicator,
                    active_rows,
                    stop_selected,
                    selected_q,
                    dqn_selected_cost,
                    action_valid,
                    soft_step_cost,
                ) = self._imagecond_dqn_selection(
                    current_state=current_state,
                    raw_tokens=raw_tokens,
                    hard_mask=hard_mask,
                    cumulative_cost=cumulative_cost,
                    terminated=terminated,
                    selection_mode=selection_mode,
                )
                dqn_q_history.append(selected_q)
                dqn_cost_history.append(dqn_selected_cost)
                dqn_valid_history.append(action_valid)
                terminated = terminated | stop_selected
            else:
                selection, acquisition_indicator, active_rows, stop_selected, soft_step_cost = self._select_next_attribute(
                    image_features=image_features,
                    current_state=current_state,
                    raw_tokens=raw_tokens,
                    prototypes=prototypes,
                    hard_mask=hard_mask,
                    cumulative_cost=cumulative_cost,
                    selection_mode=selection_mode,
                    terminated=terminated,
                    fixed_utility_scores=fixed_utility_scores,
                )
                terminated = terminated | stop_selected

            selected_token = self._materialize_selected_token(selection, raw_tokens, prototypes)
            selected_cost = torch.matmul(selection, self.cost_vector.to(img.device))
            active_mask = active_rows.to(selected_token.dtype).unsqueeze(-1)

            image_state_history.append(current_state)
            indicator_history.append(acquisition_indicator)
            selection_history.append(selection)
            selected_token_history.append(selected_token)
            # ST cost: hard in the forward query path, differentiable through selection during training.
            selected_cost_history.append(selected_cost)
            soft_step_cost_history.append(soft_step_cost)

            acquired_token_sum = acquired_token_sum + selected_token
            if not self.no_progressive_fusion:
                next_state = self._fuse_step(current_state, selected_token)
                current_state = torch.where(active_mask.bool(), next_state, current_state)
            hard_mask = torch.clamp(hard_mask + selection.detach(), max=1.0)
            # Feasibility uses the executed hard cost, detached from selector gradients.
            cumulative_cost = cumulative_cost + selected_cost.detach()
            if self.selection_policy == "imagecond_dqn_afa":
                terminated = terminated | (~self._available_under_budget(hard_mask, cumulative_cost).any(dim=1))
            if not active_rows.any():
                break

        if self.selection_policy == "gdfs_image":
            merged_features, fused_logits, fused_image = self._gdfs_merge_prediction(
                current_state=current_state,
                raw_tokens=raw_tokens,
                hard_mask=hard_mask,
            )
        else:
            if self.no_progressive_fusion and selection_history:
                current_state = self._fuse_step(image_features, acquired_token_sum)
            merged_features, fused_logits, fused_image = self._merge_prediction(current_state, acquired_token_sum)

        if selection_history:
            selections = torch.stack(selection_history, dim=0)
            selected_tokens = torch.stack(selected_token_history, dim=0)
            selected_costs = torch.stack(selected_cost_history, dim=0)
            image_states = torch.stack(image_state_history, dim=0)
            indicators = torch.stack(indicator_history, dim=0)
            straight_through_selection_cost = selected_costs.sum(dim=0)
            soft_budget_cost = torch.stack(soft_step_cost_history, dim=0).sum(dim=0)
        else:
            selections = image_features.new_zeros((0, batch_size, self.table_dim))
            selected_tokens = image_features.new_zeros((0, batch_size, self.d_token))
            selected_costs = image_features.new_zeros((0, batch_size))
            image_states = image_features.new_zeros((0, batch_size, self.in_dims))
            indicators = image_features.new_zeros((0, batch_size, self.table_dim))
            straight_through_selection_cost = image_features.new_zeros(batch_size)
            soft_budget_cost = image_features.new_zeros(batch_size)

        # The ST cost has the same forward value as the actually executed
        # one-hot path, but retains gradients through the relaxed selector.
        executed_selection_cost = straight_through_selection_cost.detach()

        if dqn_q_history:
            dqn_q_values = torch.stack(dqn_q_history, dim=0)
            dqn_action_costs = torch.stack(dqn_cost_history, dim=0)
            dqn_action_valid = torch.stack(dqn_valid_history, dim=0)
        else:
            dqn_q_values = image_features.new_zeros((0, batch_size))
            dqn_action_costs = image_features.new_zeros((0, batch_size))
            dqn_action_valid = image_features.new_zeros((0, batch_size))

        return {
            "img_logits": self.img_fc(image_features),
            "tab_logits": tab_out,
            "fused_logits": fused_logits,
            "merged_features": merged_features,
            "fused_image": fused_image,
            "image_features": image_features,
            "raw_tokens": raw_tokens,
            "contextual_tokens": contextual_tokens,
            "prototypes": prototypes,
            "selection_mask": hard_mask,
            "selection_history": selections,
            "selected_token_history": selected_tokens,
            "selection_cost_history": selected_costs,
            "total_selection_cost": executed_selection_cost,
            "executed_selection_cost": executed_selection_cost,
            "straight_through_selection_cost": straight_through_selection_cost,
            "soft_budget_cost": soft_budget_cost,
            "budget_overrun": F.relu(executed_selection_cost - self.cost_budget),
            "image_state_history": image_states,
            "indicator_history": indicators,
            "dqn_q_history": dqn_q_values,
            "dqn_action_cost_history": dqn_action_costs,
            "dqn_action_valid_history": dqn_action_valid,
        }


class ImageModelWithRTDL(BaseImageModelWithRTDL):
    def __init__(
        self,
        n_num_features,
        cat_cardinalities,
        num_classes,
        ftt,
        args,
        vaild_loader,
        model_name="resnet",
    ):
        pl.LightningModule.__init__(self)
        self.args = args
        self.learning_rate = args.learning_rate
        self.num_classes = num_classes
        self.model_name = model_name
        self.ftt = ftt
        self.net_img_clf = CostAwareImageClassifier(
            args.device,
            model_name=model_name,
            n_num_features=n_num_features,
            cat_cardinalities=cat_cardinalities,
            num_classes=num_classes,
            ftt=self.ftt,
            args=args,
        )
        if self.num_classes > 1:
            self.measure_fn = Accuracy(task="multiclass", num_classes=self.num_classes)
            self.loss_fn = F.cross_entropy
        else:
            self.measure_fn = F.mse_loss
            self.loss_fn = F.mse_loss
        self.valid_loader = vaild_loader
        self.test_count = 0

    def _compute_cost_loss(self, outputs):
        executed_cost = outputs["executed_selection_cost"]
        straight_through_cost = outputs["straight_through_selection_cost"]
        soft_budget_cost = outputs.get("soft_budget_cost", straight_through_cost)
        budget = max(float(self.net_img_clf.cost_budget), self.args.cost_eps)
        expected_cost_loss = straight_through_cost.mean() / budget
        over_budget_loss = F.relu(soft_budget_cost - budget).pow(2).mean() / (budget * budget)
        return expected_cost_loss, over_budget_loss

    def _compute_dqn_loss(self, outputs, fused_logits, label):
        q_history = outputs.get("dqn_q_history")
        valid_history = outputs.get("dqn_action_valid_history")
        cost_history = outputs.get("dqn_action_cost_history")
        if q_history is None or q_history.numel() == 0:
            return fused_logits.new_tensor(0.0)

        if self.num_classes > 1:
            terminal_loss = F.cross_entropy(fused_logits, label, reduction="none")
        else:
            terminal_loss = F.mse_loss(fused_logits, label, reduction="none")
            terminal_loss = terminal_loss.reshape(terminal_loss.size(0), -1).mean(dim=1)

        budget = max(float(self.net_img_clf.cost_budget), self.args.cost_eps)
        future_cost = torch.flip(torch.cumsum(torch.flip(cost_history, dims=[0]), dim=0), dims=[0])
        target = -terminal_loss.detach().unsqueeze(0) - self.net_img_clf.dqn_cost_lambda * (future_cost / budget)
        valid = valid_history > 0
        if not valid.any():
            return fused_logits.new_tensor(0.0)
        return F.mse_loss(q_history[valid], target[valid])

    def _shared_step(self, batch, stage: str, selection_mode: str):
        (table_features_con, table_features_cat, image_features), label = batch
        outputs = self.net_img_clf(
            image_features,
            table_features_con,
            table_features_cat,
            selection_mode=selection_mode,
        )

        fused_logits, label = self._format_outputs(outputs["fused_logits"], label)
        img_logits, _ = self._format_outputs(outputs["img_logits"], label)
        tab_logits, _ = self._format_outputs(outputs["tab_logits"], label)

        fused_loss = self.loss_fn(fused_logits, label)
        img_loss = self.loss_fn(img_logits, label)
        tab_loss = self.loss_fn(tab_logits, label)
        div_loss = self._compute_divergence_loss(
            outputs["image_state_history"],
            outputs["selected_token_history"],
            outputs["selection_history"],
        )
        expected_cost_loss, over_budget_loss = self._compute_cost_loss(outputs)
        dqn_loss = self._compute_dqn_loss(outputs, fused_logits, label)
        total_loss = (
            fused_loss
            + self.args.div_lambda * div_loss
            + self.args.cost_loss_lambda * expected_cost_loss
            + self.args.cost_budget_loss_lambda * over_budget_loss
            + self.net_img_clf.dqn_loss_lambda * dqn_loss
        )

        avg_selected = outputs["selection_mask"].sum(dim=1).mean()
        avg_cost = outputs["total_selection_cost"].mean()
        budget = outputs["total_selection_cost"].new_tensor(float(self.net_img_clf.cost_budget))
        epsilon_stop = outputs["total_selection_cost"].new_tensor(float(self.net_img_clf.epsilon_stop))
        uncertainty_stop_threshold = outputs["total_selection_cost"].new_tensor(
            float(self.net_img_clf.uncertainty_stop_threshold)
        )
        over_budget_rate = (outputs["budget_overrun"] > 0).float().mean()
        self.log(f"{stage}_img_loss", img_loss, on_step=(stage == "train"), on_epoch=True)
        self.log(f"{stage}_tab_loss", tab_loss, on_step=(stage == "train"), on_epoch=True)
        self.log(f"{stage}_fused_loss", fused_loss, on_step=(stage == "train"), on_epoch=True)
        self.log(f"{stage}_div_loss", div_loss, on_step=(stage == "train"), on_epoch=True)
        self.log(f"{stage}_cost_loss", expected_cost_loss, on_step=(stage == "train"), on_epoch=True)
        self.log(f"{stage}_over_budget_loss", over_budget_loss, on_step=(stage == "train"), on_epoch=True)
        self.log(f"{stage}_dqn_loss", dqn_loss, on_step=(stage == "train"), on_epoch=True)
        self.log(f"{stage}_selected_attr", avg_selected, on_step=(stage == "train"), on_epoch=True)
        self.log(f"{stage}_acquisition_cost", avg_cost, on_step=(stage == "train"), on_epoch=True)
        self.log(f"{stage}_budget", budget, on_step=False, on_epoch=True)
        self.log(f"{stage}_epsilon_stop", epsilon_stop, on_step=False, on_epoch=True)
        self.log(f"{stage}_uncertainty_stop_threshold", uncertainty_stop_threshold, on_step=False, on_epoch=True)
        self.log(f"{stage}_budget_usage", avg_cost / budget.clamp_min(self.args.cost_eps), on_step=(stage == "train"), on_epoch=True)
        self.log(f"{stage}_over_budget_rate", over_budget_rate, on_step=(stage == "train"), on_epoch=True)
        if stage == "train":
            self.log("loss", total_loss)
        elif stage == "val" and self.num_classes > 1:
            val_acc = self.measure_fn(fused_logits, label)
            self.log("val_acc", val_acc, on_step=False, on_epoch=True)
        self.log(f"{stage}_loss", total_loss, on_step=(stage == "train"), on_epoch=True)
        return total_loss, fused_logits, label
