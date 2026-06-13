"""Fairness constraint handlers for dynamic pricing."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


@dataclass
class ConstraintResult:
    """Result of evaluating fairness constraints."""

    violations: np.ndarray
    constraint_cost: float
    clipped_prices: np.ndarray | None = None
    details: dict = field(default_factory=dict)


class FairnessConstraint(ABC):
    """Base class for fairness constraints."""

    def __init__(
        self,
        max_essential_markup: float,
        fairness_budget: float,
        surge_threshold: float,
    ):
        self.max_essential_markup = max_essential_markup
        self.fairness_budget = fairness_budget
        self.surge_threshold = surge_threshold
        self._violation_history: list[float] = []

    @abstractmethod
    def evaluate(
        self,
        prices: np.ndarray,
        base_prices: np.ndarray,
        is_essential: np.ndarray,
        surge_active: np.ndarray,
    ) -> ConstraintResult:
        """Evaluate constraint violations for current pricing decisions."""

    @property
    def cumulative_violation_rate(self) -> float:
        """Return the average fraction of constrained products in violation."""
        if not self._violation_history:
            return 0.0
        return float(np.mean(self._violation_history))

    def reset(self) -> None:
        """Reset violation tracking for a new episode."""
        self._violation_history = []


class LagrangianConstraint(FairnessConstraint):
    """Soft constraint via Lagrangian penalty.

    Returns a constraint cost that the PPO-Lagrangian agent uses
    to update the Lagrangian multiplier. Does not clip prices.
    """

    def evaluate(
        self,
        prices: np.ndarray,
        base_prices: np.ndarray,
        is_essential: np.ndarray,
        surge_active: np.ndarray,
    ) -> ConstraintResult:
        markups = (prices - base_prices) / (base_prices + 1e-8)
        constrained_mask = is_essential & surge_active
        max_allowed = np.where(constrained_mask, self.max_essential_markup, np.inf)
        violations = markups > max_allowed
        excess = np.maximum(markups - max_allowed, 0.0)
        excess = np.where(np.isinf(max_allowed), 0.0, excess)
        if np.any(constrained_mask):
            constraint_cost = float(np.mean(excess[constrained_mask]))
            violation_fraction = float(np.mean(violations[constrained_mask]))
        else:
            constraint_cost = 0.0
            violation_fraction = 0.0
        self._violation_history.append(violation_fraction)

        return ConstraintResult(
            violations=violations,
            constraint_cost=constraint_cost,
            details={
                "markups": markups,
                "excess": excess,
                "num_violations": int(np.sum(violations)),
                "constrained_products": int(np.sum(constrained_mask)),
                "violation_fraction": violation_fraction,
                "mean_essential_markup": (
                    float(np.mean(markups[is_essential])) if np.any(is_essential) else 0.0
                ),
                "mean_non_essential_markup": (
                    float(np.mean(markups[~is_essential])) if np.any(~is_essential) else 0.0
                ),
            },
        )


class HardClipConstraint(FairnessConstraint):
    """Hard constraint that clips prices directly.

    Used as a baseline comparison. Clips essential good prices
    to the maximum allowed markup during surges.
    """

    def evaluate(
        self,
        prices: np.ndarray,
        base_prices: np.ndarray,
        is_essential: np.ndarray,
        surge_active: np.ndarray,
    ) -> ConstraintResult:
        markups = (prices - base_prices) / (base_prices + 1e-8)
        constrained_mask = is_essential & surge_active
        max_allowed = np.where(constrained_mask, self.max_essential_markup, np.inf)
        violations = markups > max_allowed
        max_prices = base_prices * (
            1.0 + np.where(np.isinf(max_allowed), markups, max_allowed)
        )
        clipped_prices = np.minimum(prices, max_prices)
        excess = np.maximum(markups - max_allowed, 0.0)
        excess = np.where(np.isinf(max_allowed), 0.0, excess)
        if np.any(constrained_mask):
            constraint_cost = float(np.mean(excess[constrained_mask]))
            violation_fraction = float(np.mean(violations[constrained_mask]))
        else:
            constraint_cost = 0.0
            violation_fraction = 0.0
        self._violation_history.append(violation_fraction)

        return ConstraintResult(
            violations=violations,
            constraint_cost=constraint_cost,
            clipped_prices=clipped_prices,
            details={
                "markups": markups,
                "num_violations": int(np.sum(violations)),
                "num_clipped": int(np.sum(clipped_prices < prices)),
                "constrained_products": int(np.sum(constrained_mask)),
                "violation_fraction": violation_fraction,
            },
        )


def create_constraint(config: dict) -> FairnessConstraint:
    """Factory function to create a constraint handler from config."""
    constraint_type = config.get("constraint_type", "lagrangian")
    kwargs = {
        "max_essential_markup": config["max_essential_markup"],
        "fairness_budget": config["fairness_budget"],
        "surge_threshold": config["surge_detection_threshold"],
    }
    if constraint_type == "lagrangian":
        return LagrangianConstraint(**kwargs)
    elif constraint_type == "hard_clip":
        return HardClipConstraint(**kwargs)
    else:
        raise ValueError(f"Unknown constraint type: {constraint_type}")
