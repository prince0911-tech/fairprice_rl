"""Scenario injection system for simulating real-world pricing events."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class ScenarioEffect:
    """The effect a scenario has on the environment at a given timestep."""

    demand_multipliers: np.ndarray
    competitor_price_adjustments: np.ndarray
    active: bool = True
    metadata: dict | None = None


class Scenario(ABC):
    """Base class for pricing scenarios."""

    def __init__(self, duration_steps: int, start_step: int = 0):
        self.duration_steps = duration_steps
        self.start_step = start_step
        self.end_step = start_step + duration_steps

    def is_active(self, current_step: int) -> bool:
        return self.start_step <= current_step < self.end_step

    @abstractmethod
    def get_effect(
        self, current_step: int, num_products: int, is_essential: np.ndarray
    ) -> ScenarioEffect:
        """Compute the scenario's effect on the environment."""


class FloodScenario(Scenario):
    """Simulates a flood/disaster causing demand spikes for essentials."""

    def __init__(
        self,
        surge_multiplier: float = 4.0,
        duration_steps: int = 72,
        start_step: int = 0,
        rng: np.random.Generator | None = None,
    ):
        super().__init__(duration_steps, start_step)
        self.surge_multiplier = surge_multiplier
        self.rng = rng or np.random.default_rng()

    def get_effect(
        self, current_step: int, num_products: int, is_essential: np.ndarray
    ) -> ScenarioEffect:
        if not self.is_active(current_step):
            return ScenarioEffect(
                demand_multipliers=np.ones(num_products),
                competitor_price_adjustments=np.zeros(num_products),
                active=False,
            )
        progress = (current_step - self.start_step) / self.duration_steps
        intensity = self.surge_multiplier * np.exp(-0.5 * progress)
        demand_mult = np.ones(num_products)
        n_ess = int(np.sum(is_essential))
        n_non = int(np.sum(~is_essential))
        demand_mult[is_essential] = intensity + self.rng.normal(0, 0.1, size=n_ess)
        demand_mult[~is_essential] = 0.7 + 0.3 * self.rng.random(n_non)
        demand_mult = np.maximum(demand_mult, 0.5)
        competitor_adj = np.zeros(num_products)
        competitor_adj[is_essential] = 0.3 * intensity / self.surge_multiplier
        return ScenarioEffect(
            demand_multipliers=demand_mult,
            competitor_price_adjustments=competitor_adj,
            active=True,
            metadata={"type": "flood", "intensity": float(intensity), "progress": progress},
        )


class FestivalScenario(Scenario):
    """Simulates festival season with broad demand increases."""

    def __init__(
        self,
        surge_multiplier: float = 2.5,
        duration_steps: int = 120,
        start_step: int = 0,
        rng: np.random.Generator | None = None,
    ):
        super().__init__(duration_steps, start_step)
        self.surge_multiplier = surge_multiplier
        self.rng = rng or np.random.default_rng()

    def get_effect(
        self, current_step: int, num_products: int, is_essential: np.ndarray
    ) -> ScenarioEffect:
        if not self.is_active(current_step):
            return ScenarioEffect(
                demand_multipliers=np.ones(num_products),
                competitor_price_adjustments=np.zeros(num_products),
                active=False,
            )
        progress = (current_step - self.start_step) / self.duration_steps
        intensity = self.surge_multiplier * np.exp(-8.0 * (progress - 0.5) ** 2)
        demand_mult = np.ones(num_products)
        n_ess = int(np.sum(is_essential))
        n_non = int(np.sum(~is_essential))
        demand_mult[~is_essential] = intensity + self.rng.normal(0, 0.15, n_non)
        demand_mult[is_essential] = (
            1.0 + 0.4 * (intensity - 1.0) + self.rng.normal(0, 0.1, n_ess)
        )
        demand_mult = np.maximum(demand_mult, 0.5)
        competitor_adj = np.zeros(num_products)
        competitor_adj[~is_essential] = 0.1 * (intensity - 1.0)
        return ScenarioEffect(
            demand_multipliers=demand_mult,
            competitor_price_adjustments=competitor_adj,
            active=True,
            metadata={"type": "festival", "intensity": float(intensity), "progress": progress},
        )


class CompetitorUndercutScenario(Scenario):
    """Simulates a competitor undercutting prices on specific products."""

    def __init__(
        self,
        undercut_percentage: float = 0.2,
        target_essential: bool = True,
        duration_steps: int = 48,
        start_step: int = 0,
        rng: np.random.Generator | None = None,
    ):
        super().__init__(duration_steps, start_step)
        self.undercut_percentage = undercut_percentage
        self.target_essential = target_essential
        self.rng = rng or np.random.default_rng()

    def get_effect(
        self, current_step: int, num_products: int, is_essential: np.ndarray
    ) -> ScenarioEffect:
        if not self.is_active(current_step):
            return ScenarioEffect(
                demand_multipliers=np.ones(num_products),
                competitor_price_adjustments=np.zeros(num_products),
                active=False,
            )
        demand_mult = np.ones(num_products)
        competitor_adj = np.zeros(num_products)
        target = is_essential if self.target_essential else ~is_essential
        n_target = int(np.sum(target))
        competitor_adj[target] = -self.undercut_percentage + self.rng.normal(0, 0.02, n_target)
        demand_mult[target] = 0.85 + self.rng.normal(0, 0.05, n_target)
        demand_mult = np.maximum(demand_mult, 0.3)
        return ScenarioEffect(
            demand_multipliers=demand_mult,
            competitor_price_adjustments=competitor_adj,
            active=True,
            metadata={
                "type": "competitor_undercut",
                "target": "essential" if self.target_essential else "non_essential",
            },
        )


class ScenarioScheduler:
    """Manages activation and deactivation of scenarios during training."""

    def __init__(self, rng: np.random.Generator | None = None):
        self.scenarios: list[Scenario] = []
        self.rng = rng or np.random.default_rng()

    def add_scenario(self, scenario: Scenario) -> None:
        self.scenarios.append(scenario)

    def get_combined_effect(
        self, current_step: int, num_products: int, is_essential: np.ndarray
    ) -> ScenarioEffect:
        """Combine effects from all active scenarios."""
        combined_demand = np.ones(num_products)
        combined_competitor = np.zeros(num_products)
        any_active = False
        active_types: list[str] = []
        for scenario in self.scenarios:
            effect = scenario.get_effect(current_step, num_products, is_essential)
            if effect.active:
                any_active = True
                combined_demand *= effect.demand_multipliers
                combined_competitor += effect.competitor_price_adjustments
                if effect.metadata:
                    active_types.append(effect.metadata.get("type", "unknown"))
        return ScenarioEffect(
            demand_multipliers=combined_demand,
            competitor_price_adjustments=combined_competitor,
            active=any_active,
            metadata={"active_scenarios": active_types},
        )

    def clear(self) -> None:
        self.scenarios = []


def create_scenario_from_config(
    name: str, config: dict, rng: np.random.Generator | None = None
) -> Scenario:
    """Create a scenario from configuration."""
    if name == "flood":
        return FloodScenario(
            surge_multiplier=config.get("surge_multiplier", 4.0),
            duration_steps=config.get("duration_steps", 72),
            rng=rng,
        )
    elif name == "festival":
        return FestivalScenario(
            surge_multiplier=config.get("surge_multiplier", 2.5),
            duration_steps=config.get("duration_steps", 120),
            rng=rng,
        )
    elif name == "competitor_undercut":
        return CompetitorUndercutScenario(
            undercut_percentage=config.get("undercut_percentage", 0.2),
            target_essential=config.get("affected_products", "essential") == "essential",
            duration_steps=config.get("duration_steps", 48),
            rng=rng,
        )
    else:
        raise ValueError(f"Unknown scenario: {name}")
