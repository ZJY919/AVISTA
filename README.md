# AVISTA: Core Implementation

This repository contains the core implementation of AVISTA (Adaptive Vision-Informed Sequential Tabular Acquisition), a sample-specific, cost-aware sequential attribute acquisition framework for image-tabular prediction.

AVISTA adaptively determines which supplementary attributes to acquire for each instance based on initially available visual information, previously acquired evidence, and acquisition costs.

## Contents

- `src/model_backbone.py`: shared image encoder, tabular tokenizer, recurrent
  fusion, prediction head, and positive-alignment regularizer.
- `src/model_costaware.py`: prototype-before-query scoring, candidate-specific
  calibration, hard feasibility masking, explicit zero-cost STOP, sequential
  query--fuse--rescore execution, and differentiable cost control.
- `src/cost/`: ordered cost definitions for the seven reported datasets.
- `src/config.py`: compact model configuration.
- `configs/paper_protocols.json`: paper budgets, cost scenarios, seed set, and
  reported hyperparameter search spaces.
- `tests/`: checks for the query-before-value gradient path, differentiable
  executed cost, STOP semantics, and non-fixed acquisition horizon.

`num_feature=0` means that the acquisition horizon is the number of candidate
attributes, capped by `num_selection`. It does not impose a four-step limit.
Execution can terminate earlier by choosing STOP, exhausting the budget, or
emptying the feasible candidate set.

The selector never scores candidate values. During training, the forward path
uses only the hard-selected value token, while its straight-through gradient is
routed through value-free attribute prototypes. Hard executed cost controls the
remaining-budget mask and reported cost; straight-through and relaxed costs
provide gradients for the two cost terms.

Run the consistency checks with:

```bash
python -m pytest -q
```
