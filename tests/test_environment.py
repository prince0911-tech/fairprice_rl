"""Tests for the DynamicPricingEnv."""

import numpy as np
import pytest

from fairprice_rl.environment import DynamicPricingEnv
from fairprice_rl.scenarios import ScenarioScheduler, FloodScenario


class TestEnvironmentSpaces:
    """Test observation and action space properties."""

    def test_observation_space_shape(self, env, config):
        num_products = config["environment"]["num_products"]
        expected_shape = (num_products * 7,)
        assert env.observation_space.shape == expected_shape

    def test_action_space_shape(self, env, config):
        num_products = config["environment"]["num_products"]
        assert env.action_space.shape == (num_products,)

    def test_action_space_bounds(self, env):
        assert env.action_space.low.min() == pytest.approx(0.5)
        assert env.action_space.high.max() == pytest.approx(3.0)


class TestEnvironmentReset:
    """Test environment reset behavior."""

    def test_reset_returns_valid_observation(self, env):
        obs, info = env.reset(seed=42)
        assert obs.shape == env.observation_space.shape
        assert not np.any(np.isnan(obs))
        assert not np.any(np.isinf(obs))

    def test_reset_returns_info_dict(self, env):
        _, info = env.reset(seed=42)
        assert "revenue" in info
        assert "is_essential" in info
        assert "step" in info

    def test_reset_with_different_seeds_gives_different_states(self, env):
        obs1, _ = env.reset(seed=42)
        obs2, _ = env.reset(seed=123)
        assert not np.allclose(obs1, obs2)

    def test_essential_products_count(self, env, config):
        env.reset(seed=42)
        assert np.sum(env.is_essential) == config["environment"]["num_essential"]


class TestEnvironmentStep:
    """Test environment step behavior."""

    def test_step_with_random_action(self, env):
        env.reset(seed=42)
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == env.observation_space.shape
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)

    def test_step_returns_constraint_cost(self, env):
        env.reset(seed=42)
        action = env.action_space.sample()
        _, _, _, _, info = env.step(action)
        assert "constraint_cost" in info
        assert isinstance(info["constraint_cost"], float)

    def test_episode_terminates_at_max_steps(self, env, config):
        env.reset(seed=42)
        max_steps = config["environment"]["max_steps"]
        for i in range(max_steps):
            action = env.action_space.sample()
            _, _, terminated, _, _ = env.step(action)
            if i < max_steps - 1:
                assert not terminated
        assert terminated

    def test_revenue_is_non_negative(self, env):
        env.reset(seed=42)
        for _ in range(5):
            action = env.action_space.sample()
            _, _, _, _, info = env.step(action)
            assert info["revenue"] >= 0

    def test_reward_includes_fairness_penalty(self, config):
        config = {
            **config,
            "fairness": {**config["fairness"], "reward_penalty_coef": 20.0},
        }
        env = DynamicPricingEnv(config)
        env.reset(seed=42)

        action = np.ones(env.num_products, dtype=np.float32)
        action[env.is_essential] = 3.0

        _, reward, _, _, info = env.step(action)

        assert info["fairness_penalty"] >= 0
        assert reward == pytest.approx(info["revenue_reward"] - info["fairness_penalty"])

    def test_violation_rate_is_fractional(self, config):
        env = DynamicPricingEnv(config)
        env.reset(seed=42)
        env.surge_active = np.zeros(env.num_products, dtype=bool)
        env.surge_active[:2] = True

        prices = env.base_prices.copy()
        prices[0] *= 1.5
        prices[1] *= 1.0

        result = env.constraint.evaluate(
            prices, env.base_prices, env.is_essential, env.surge_active
        )

        assert result.details["violation_fraction"] == pytest.approx(0.5)


class TestSurgeDetection:
    """Test surge detection logic."""

    def test_surge_detected_with_high_demand(self, config):
        scheduler = ScenarioScheduler(rng=np.random.default_rng(42))
        flood = FloodScenario(
            surge_multiplier=4.0,
            duration_steps=20,
            start_step=0,
            rng=np.random.default_rng(42),
        )
        scheduler.add_scenario(flood)
        env = DynamicPricingEnv(config, scheduler)
        env.reset(seed=42)

        # Run a few steps to let surge build
        for _ in range(3):
            action = np.ones(env.num_products, dtype=np.float32)
            env.step(action)

        # During flood, essential products should have surge detected
        assert np.any(env.surge_active)


class TestScenarioInjection:
    """Test scenario injection into environment."""

    def test_env_with_flood_scenario(self, config, scheduler_with_flood):
        env = DynamicPricingEnv(config, scheduler_with_flood)
        obs, _ = env.reset(seed=42)
        assert obs.shape == env.observation_space.shape

        # Run through episode
        for _ in range(5):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated:
                break
        assert info["revenue"] >= 0
