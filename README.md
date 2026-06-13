# FairPrice-RL

FairPrice-RL is a constrained reinforcement learning project for ethical dynamic pricing. The goal is to learn pricing policies that improve revenue while limiting unfair markups on essential goods during demand surges such as floods, festivals, and competitor shocks.

This project was built as a compact research-style implementation around:
- a custom Gymnasium pricing environment
- PPO-Lagrangian for constrained policy optimization
- fairness-aware reward shaping
- baseline comparison against random, rule-based, and hard-clip safety policies

## Problem Statement

Dynamic pricing can improve efficiency and revenue, but unconstrained price optimization can become harmful when demand spikes affect essential items. This project studies whether reinforcement learning can learn a better revenue-fairness tradeoff than simple baselines.

The fairness rule used here is:
- essential products should not exceed a configurable markup cap during detected demand surges

## Method

The system models a store with multiple products, inventory, stochastic demand, competitor pricing, and scenario-driven shocks.

Observation features include:
- base price
- inventory level
- demand index
- competitor price
- essential vs non-essential category
- surge indicator
- time-of-week feature

Action:
- one continuous price multiplier per product in the range `[0.5, 3.0]`

Training approach:
- PPO actor-critic policy
- Lagrangian constraint handling for fairness violations
- direct fairness penalty added to reward
- evaluation across multiple stress scenarios

## Scenarios

The environment includes three scenarios:
- `flood`: strong surge in demand for essentials
- `festival`: broader seasonal demand spike
- `competitor_undercut`: competitor reduces prices on targeted products

## Repository Structure

```text
src/fairprice_rl/
  environment.py     # Dynamic pricing simulator
  agent.py           # PPO-Lagrangian agent
  constraint.py      # Fairness constraint logic
  train.py           # Training loop
  evaluate.py        # Evaluation and baseline comparison helpers
  scenarios.py       # Scenario injection system
  visualization.py   # Plot generation

scripts/
  run_experiment.py
  compare_baselines.py

configs/
  default.yaml
  fairness_tuned.yaml
  fairness_tuned_v2.yaml
  smoke.yaml

tests/
  test_environment.py
  test_constraint.py
  test_agent.py
```

## Main Result

After improving the fairness metric and reward shaping, the `fairness_tuned` run produced a meaningful revenue-fairness tradeoff:

| Method | Avg Revenue | Avg Violation Rate |
| --- | ---: | ---: |
| FairPrice-RL | 130,094,266 | 0.5580 |
| Random Baseline | 136,555,220 | 0.7146 |
| Rule-Based Baseline | 123,310,553 | 0.0000 |
| Hard-Clip Baseline | 123,310,553 | 0.0000 |

Interpretation:
- the RL policy improves fairness significantly over random pricing
- the RL policy still earns more revenue than the strict safety baselines
- the final learned policy sits between profitability and strict fairness, which is the intended constrained RL behavior

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -e .[dev]
```

## Quick Start For Reviewers

For a fast end-to-end check on a laptop:

```bash
python -m pytest
python scripts/run_experiment.py train --config configs/smoke.yaml
python scripts/run_experiment.py evaluate --config configs/smoke.yaml --checkpoint checkpoints/smoke/best_model.pt
python scripts/compare_baselines.py --config configs/smoke.yaml --checkpoint checkpoints/smoke/best_model.pt --skip-training --episodes 5
```

This smoke config is intentionally small so the pipeline can be verified quickly without a long training run.

## How To Run

Train with the default config:

```bash
python scripts/run_experiment.py train --config configs/default.yaml
```

Evaluate a trained checkpoint:

```bash
python scripts/run_experiment.py evaluate --config configs/fairness_tuned.yaml --checkpoint checkpoints/fairness_tuned/best_model.pt
```

Compare against baselines:

```bash
python scripts/compare_baselines.py --config configs/fairness_tuned.yaml --checkpoint checkpoints/fairness_tuned/best_model.pt --skip-training
```

Fast smoke run:

```bash
python scripts/run_experiment.py train --config configs/smoke.yaml
```

## Testing

Run the full test suite:

```bash
python -m pytest
```

The fairness and environment tests were validated after the latest updates.

## Why This Project Matters

This project combines:
- reinforcement learning
- constrained optimization
- simulation design
- fairness-aware decision making

It is intended as a practical ML systems project that demonstrates both modeling and responsible optimization, rather than optimizing for revenue alone.

## Future Improvements

- stronger fairness-oriented training with faster convergence
- richer demand elasticity and customer behavior modeling
- better logging of category-wise pricing behavior over time
- cleaner experiment tracking across configs and seeds

## Author

Built by Prince as an ML project exploring ethical dynamic pricing with constrained reinforcement learning.
