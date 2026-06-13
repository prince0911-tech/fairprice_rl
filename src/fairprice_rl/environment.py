"""Gymnasium-compatible dynamic pricing environment."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from fairprice_rl.constraint import FairnessConstraint, create_constraint
from fairprice_rl.scenarios import ScenarioScheduler


class DynamicPricingEnv(gym.Env):
    """Dynamic pricing environment with fairness constraints.

    Observation per product (7 features):
        0: normalized base price
        1: normalized current inventory
        2: normalized demand index
        3: normalized competitor price
        4: is_essential (0 or 1)
        5: surge_indicator (0 or 1)
        6: time_of_week (0 to 1)

    Action: continuous price multiplier per product in [0.5, 3.0]
    """

    metadata = {"render_modes": []}

    def __init__(self, config: dict, scenario_scheduler: ScenarioScheduler | None = None):
        super().__init__()
        env_cfg = config["environment"]
        self.fairness_cfg = config["fairness"]

        self.num_products = env_cfg["num_products"]
        self.num_essential = env_cfg["num_essential"]
        self.num_non_essential = env_cfg["num_non_essential"]
        self.max_steps = env_cfg["max_steps"]

        self.essential_price_range = env_cfg["base_prices"]["essential_range"]
        self.non_essential_price_range = env_cfg["base_prices"]["non_essential_range"]

        self.demand_cfg = env_cfg["demand"]
        self.competition_cfg = env_cfg["competition"]
        self.inventory_cfg = env_cfg["inventory"]

        self.surge_threshold = self.fairness_cfg["surge_detection_threshold"]
        self.reward_penalty_coef = self.fairness_cfg.get("reward_penalty_coef", 0.0)
        self.constraint: FairnessConstraint = create_constraint(self.fairness_cfg)
        self.scenario_scheduler = scenario_scheduler or ScenarioScheduler()

        # Observation: num_products x 7 features, flattened
        obs_size = self.num_products * 7
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_size,), dtype=np.float32
        )
        # Action: price multiplier per product
        self.action_space = spaces.Box(
            low=0.5, high=3.0, shape=(self.num_products,), dtype=np.float32
        )

        self._rng: np.random.Generator | None = None
        self._step_count = 0
        self.base_prices = np.zeros(self.num_products, dtype=np.float32)
        self.is_essential = np.zeros(self.num_products, dtype=bool)
        self.inventory = np.zeros(self.num_products, dtype=np.float32)
        self.base_demand = np.zeros(self.num_products, dtype=np.float32)
        self.current_demand = np.zeros(self.num_products, dtype=np.float32)
        self.competitor_prices = np.zeros(self.num_products, dtype=np.float32)
        self.surge_active = np.zeros(self.num_products, dtype=bool)

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self._rng = np.random.default_rng(seed)
        self._step_count = 0
        self.constraint.reset()

        # Set up product categories
        self.is_essential = np.zeros(self.num_products, dtype=bool)
        self.is_essential[: self.num_essential] = True

        # Generate base prices
        ess_lo, ess_hi = self.essential_price_range
        non_lo, non_hi = self.non_essential_price_range
        self.base_prices = np.zeros(self.num_products, dtype=np.float32)
        self.base_prices[self.is_essential] = self._rng.uniform(
            ess_lo, ess_hi, self.num_essential
        ).astype(np.float32)
        self.base_prices[~self.is_essential] = self._rng.uniform(
            non_lo, non_hi, self.num_non_essential
        ).astype(np.float32)

        # Initialize inventory
        inv_lo, inv_hi = self.inventory_cfg["initial_range"]
        self.inventory = self._rng.uniform(
            inv_lo, inv_hi, self.num_products
        ).astype(np.float32)

        # Initialize demand
        self.base_demand = (
            self._rng.normal(
                self.demand_cfg["base_mean"],
                self.demand_cfg["base_std"],
                self.num_products,
            )
            .clip(10)
            .astype(np.float32)
        )
        self.current_demand = self.base_demand.copy()

        # Initialize competitor prices near base
        self.competitor_prices = self.base_prices * (
            1.0 + self._rng.normal(0, 0.05, self.num_products).astype(np.float32)
        )

        self.surge_active = np.zeros(self.num_products, dtype=bool)

        obs = self._get_observation()
        info = self._get_info(np.zeros(self.num_products, dtype=np.float32))
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.clip(action, 0.5, 3.0).astype(np.float32)
        prices = self.base_prices * action

        # Update demand with scenarios, seasonality, and stochastic surges
        self._update_demand()

        # Detect surges
        self.surge_active = self.current_demand > (self.surge_threshold * self.base_demand)

        # Evaluate fairness constraints
        constraint_result = self.constraint.evaluate(
            prices, self.base_prices, self.is_essential, self.surge_active
        )

        # If hard clip, use clipped prices
        if constraint_result.clipped_prices is not None:
            prices = constraint_result.clipped_prices

        # Calculate sales: min(demand, inventory), with price elasticity
        price_ratio = prices / (self.competitor_prices + 1e-8)
        elasticity = np.where(self.is_essential, -0.3, -1.2)
        demand_adjustment = np.power(price_ratio, elasticity)
        adjusted_demand = self.current_demand * demand_adjustment
        adjusted_demand = np.maximum(adjusted_demand, 0)
        sales = np.minimum(adjusted_demand, self.inventory)

        # Revenue
        revenue = float(np.sum(prices * sales))

        # Update inventory
        self.inventory = np.maximum(self.inventory - sales, 0)
        self.inventory += self.inventory_cfg["restock_rate"]

        # Update competitor prices
        self._update_competitor_prices()

        self._step_count += 1
        terminated = self._step_count >= self.max_steps
        truncated = False

        # Normalize revenue to reasonable reward scale
        max_possible = float(np.sum(self.base_prices * 3.0 * self.base_demand))
        revenue_reward = revenue / (max_possible + 1e-8) * 100.0
        fairness_penalty = self.reward_penalty_coef * constraint_result.constraint_cost
        reward = revenue_reward - fairness_penalty

        obs = self._get_observation()
        info = self._get_info(prices, revenue, constraint_result.constraint_cost, sales)
        info["constraint_cost"] = constraint_result.constraint_cost
        info["constraint_details"] = constraint_result.details
        info["revenue_reward"] = revenue_reward
        info["fairness_penalty"] = fairness_penalty
        info["reward"] = reward

        return obs, reward, terminated, truncated, info

    def _update_demand(self) -> None:
        """Update current demand with seasonality, stochastic surges, and scenarios."""
        assert self._rng is not None
        t = self._step_count

        # Seasonality
        amplitude = self.demand_cfg["seasonality_amplitude"]
        seasonality = 1.0 + amplitude * np.sin(2 * np.pi * t / self.max_steps)

        # Stochastic surges
        surge_prob = self.demand_cfg["surge_probability"]
        surge_lo, surge_hi = self.demand_cfg["surge_multiplier_range"]
        surge_mask = self._rng.random(self.num_products) < surge_prob
        surge_mult = np.ones(self.num_products)
        n_surging = int(np.sum(surge_mask))
        if n_surging > 0:
            surge_mult[surge_mask] = self._rng.uniform(surge_lo, surge_hi, n_surging)

        # Scenario effects
        scenario_effect = self.scenario_scheduler.get_combined_effect(
            t, self.num_products, self.is_essential
        )

        # Combine all demand factors
        noise = 1.0 + self._rng.normal(0, 0.05, self.num_products)
        self.current_demand = (
            self.base_demand
            * seasonality
            * surge_mult
            * scenario_effect.demand_multipliers
            * noise
        ).clip(1).astype(np.float32)

        # Apply scenario competitor adjustments
        if scenario_effect.active:
            self.competitor_prices *= (
                1.0 + scenario_effect.competitor_price_adjustments
            ).astype(np.float32)

    def _update_competitor_prices(self) -> None:
        """Update competitor prices with noise and occasional undercuts."""
        assert self._rng is not None
        if not self.competition_cfg["enabled"]:
            return
        noise_std = self.competition_cfg["price_noise_std"]
        undercut_prob = self.competition_cfg["undercut_probability"]
        noise = self._rng.normal(0, noise_std, self.num_products).astype(np.float32)
        self.competitor_prices *= 1.0 + noise
        undercut_mask = self._rng.random(self.num_products) < undercut_prob
        self.competitor_prices[undercut_mask] *= 0.95
        self.competitor_prices = np.maximum(
            self.competitor_prices, self.base_prices * 0.5
        )

    def _get_observation(self) -> np.ndarray:
        """Build flattened observation vector."""
        max_price = max(self.non_essential_price_range[1], self.essential_price_range[1])
        inv_hi = self.inventory_cfg["initial_range"][1]
        demand_max = self.demand_cfg["base_mean"] * 5.0
        time_feat = self._step_count / max(self.max_steps, 1)

        features = np.column_stack([
            self.base_prices / max_price,
            self.inventory / inv_hi,
            self.current_demand / demand_max,
            self.competitor_prices / max_price,
            self.is_essential.astype(np.float32),
            self.surge_active.astype(np.float32),
            np.full(self.num_products, time_feat, dtype=np.float32),
        ])
        return features.flatten().astype(np.float32)

    def _get_info(
        self,
        prices: np.ndarray,
        revenue: float = 0.0,
        constraint_cost: float = 0.0,
        sales: np.ndarray | None = None,
    ) -> dict[str, Any]:
        return {
            "revenue": revenue,
            "constraint_cost": constraint_cost,
            "surge_active": self.surge_active.copy(),
            "prices": prices.copy(),
            "demand": self.current_demand.copy(),
            "inventory": self.inventory.copy(),
            "is_essential": self.is_essential.copy(),
            "sales": sales.copy() if sales is not None else np.zeros(self.num_products),
            "step": self._step_count,
            "violation_rate": self.constraint.cumulative_violation_rate,
        }
