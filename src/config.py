from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class AcquisitionConfig:
    """Configuration shared by the core model and controlled acquisitions."""

    dataset: str
    device: int = 0
    selection_policy: str = "learned"
    num_selection: int = 10_000
    num_feature: int = 0
    d_token: int = 64
    selector_attn_dim: int = 128
    merge_type: str = "concat"
    learning_rate: float = 1e-4
    ftt_lr: float = 3e-5
    gumbel_tau: float = 1.0
    cost_scenario: str = "uniform"
    cost_vector_path: str = ""
    cost_budget: float = 0.0
    cost_budget_scale: float = 1.5
    cost_score_mode: str = "subtract"
    cost_score_lambda: float = 0.05
    cost_loss_lambda: float = 0.01
    cost_budget_loss_lambda: float = 0.05
    cost_eps: float = 1e-6
    div_lambda: float = 1.0
    epsilon_stop: float = 0.0
    disable_stop_action: bool = False
    disable_prototype_matching: bool = False
    disable_calibration_head: bool = False
    disable_sequential_rescore: bool = False
    apply_epsilon_stop_during_train: bool = True
    uncertainty_stop_threshold: float = 0.5
    gdfs_hidden_dim: int = 512
    gdfs_dropout: float = 0.1
    dqn_cost_lambda: float = 0.05
    dqn_loss_lambda: float = 0.1
    baseline_feature_scores: List[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.num_feature < 0:
            raise ValueError("num_feature must be non-negative")
        if self.disable_prototype_matching and self.disable_calibration_head:
            raise ValueError("prototype matching and calibration cannot both be disabled")
