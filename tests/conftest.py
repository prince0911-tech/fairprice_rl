"""Shared pytest fixtures for FairPrice-RL tests."""

import pytest
import numpy as np

from fairprice_rl.utils import load_config
from fairprice_rl.environment import DynamicPricingEnv
from fairprice_rl.agent import PPOLagrangianAgent
from fairprice_rl.scenarios import (
    FloodScenario,
    FestivalScenario,
    ScenarioScheduler,
)


@pytest.fixture
def config():
    """Minimal config for fast tests."""
    return {
        "environment": {
            "num_products": 10,
            "num_essential": 4,
            "num_non_essential": 6,
            "max_steps": 20,
            "base_prices": {
                "essential_range": [5.0, 50.0],
                "non_essential_range": [10.0, 100.0],
            },
            "demand": {
                "base_mean": 50,
                "base_std": 10,
                "surge_multiplier_range": [2.0, 4.0],
                "surge_probability": 0.1,
                "seasonality_amplitude": 0.2,
            },
            "competition": {
                "enabled": True,
                "price_noise_std": 0.05,
                "undercut_probability": 0.1,
            },
            "inventory": {
                "initial_range": [100, 500],
                "restock_rate": 20,
            },
        },
        "fairness": {
            "max_essential_markup": 0.15,
            "fairness_budget": 0.05,
            "surge_detection_threshold": 1.5,
            "constraint_type": "lagrangian",
            "reward_penalty_coef": 10.0,
        },
        "agent": {
            "algorithm": "ppo_lagrangian",
            "hidden_sizes": [32, 32],
            "learning_rate": 3e-4,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_epsilon": 0.2,
            "entropy_coef": 0.01,
            "value_coef": 0.5,
            "max_grad_norm": 0.5,
            "ppo_epochs": 2,
            "batch_size": 8,
            "rollout_steps": 32,
            "lagrangian": {
                "initial_lambda": 0.1,
                "lambda_lr": 0.05,
                "lambda_max": 10.0,
            },
        },
        "training": {
            "total_timesteps": 100,
            "eval_frequency": 50,
            "eval_episodes": 2,
            "checkpoint_frequency": 100,
            "seed": 42,
            "log_dir": "test_logs/",
            "checkpoint_dir": "test_checkpoints/",
        },
        "scenarios": {
            "flood": {
                "surge_multiplier": 3.0,
                "duration_steps": 10,
            },
            "festival": {
                "surge_multiplier": 2.0,
                "duration_steps": 15,
            },
        },
    }


@pytest.fixture
def env(config):
    """Create a test environment."""
    environment = DynamicPricingEnv(config)
    return environment


@pytest.fixture
def agent(config):
    """Create a test agent."""
    obs_dim = config["environment"]["num_products"] * 7
    action_dim = config["environment"]["num_products"]
    return PPOLagrangianAgent(config, obs_dim, action_dim)


@pytest.fixture
def flood_scenario():
    """Create a flood scenario for testing."""
    return FloodScenario(
        surge_multiplier=3.0,
        duration_steps=10,
        rng=np.random.default_rng(42),
    )


@pytest.fixture
def festival_scenario():
    """Create a festival scenario for testing."""
    return FestivalScenario(
        surge_multiplier=2.0,
        duration_steps=15,
        rng=np.random.default_rng(42),
    )


@pytest.fixture
def scheduler_with_flood(flood_scenario):
    """Create a scheduler with a flood scenario."""
    scheduler = ScenarioScheduler(rng=np.random.default_rng(42))
    scheduler.add_scenario(flood_scenario)
    return scheduler
