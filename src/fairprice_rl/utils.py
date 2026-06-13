"""Utility functions for FairPrice-RL."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def set_seed(seed: int) -> None:
    """Set random seed for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(path: str | Path) -> dict[str, Any]:
    """Load YAML configuration file with defaults."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path) as f:
        config = yaml.safe_load(f)
    return _apply_defaults(config)


def _apply_defaults(config: dict[str, Any]) -> dict[str, Any]:
    """Apply default values for any missing configuration keys."""
    defaults = {
        "environment": {
            "num_products": 50,
            "num_essential": 15,
            "num_non_essential": 35,
            "max_steps": 168,
            "base_prices": {
                "essential_range": [5.0, 200.0],
                "non_essential_range": [10.0, 500.0],
            },
            "demand": {
                "base_mean": 100,
                "base_std": 20,
                "surge_multiplier_range": [2.0, 5.0],
                "surge_probability": 0.15,
                "seasonality_amplitude": 0.3,
            },
            "competition": {
                "enabled": True,
                "price_noise_std": 0.05,
                "undercut_probability": 0.1,
            },
            "inventory": {
                "initial_range": [200, 1000],
                "restock_rate": 50,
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
            "hidden_sizes": [256, 256, 128],
            "learning_rate": 3e-4,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_epsilon": 0.2,
            "entropy_coef": 0.01,
            "value_coef": 0.5,
            "max_grad_norm": 0.5,
            "ppo_epochs": 10,
            "batch_size": 64,
            "rollout_steps": 2048,
            "lagrangian": {
                "initial_lambda": 0.1,
                "lambda_lr": 0.05,
                "lambda_max": 100.0,
            },
        },
        "training": {
            "total_timesteps": 500000,
            "eval_frequency": 10000,
            "eval_episodes": 20,
            "checkpoint_frequency": 50000,
            "seed": 42,
            "log_dir": "logs/",
            "checkpoint_dir": "checkpoints/",
        },
    }
    return _deep_merge(defaults, config)


def _deep_merge(base: dict, override: dict) -> dict:
    """Deep merge two dictionaries, with override taking precedence."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def setup_logging(log_dir: str | Path) -> Any:
    """Set up TensorBoard logging."""
    from torch.utils.tensorboard import SummaryWriter

    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    return SummaryWriter(log_dir=str(log_dir))


class RunningMeanStd:
    """Tracks running mean and standard deviation for observation normalization."""

    def __init__(self, shape: tuple[int, ...] = (), epsilon: float = 1e-8):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon
        self.epsilon = epsilon

    def update(self, batch: np.ndarray) -> None:
        """Update running statistics with a new batch of data."""
        batch = np.asarray(batch, dtype=np.float64)
        if batch.ndim == 1:
            batch = batch.reshape(1, -1)
        batch_mean = batch.mean(axis=0)
        batch_var = batch.var(axis=0)
        batch_count = batch.shape[0]
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(
        self, batch_mean: np.ndarray, batch_var: np.ndarray, batch_count: int
    ) -> None:
        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / total_count
        self.mean = new_mean
        self.var = m2 / total_count
        self.count = total_count

    def normalize(self, x: np.ndarray) -> np.ndarray:
        """Normalize input using running statistics."""
        return (x - self.mean) / np.sqrt(self.var + self.epsilon)


def explained_variance(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """Compute explained variance between predictions and targets."""
    var_true = np.var(y_true)
    if var_true == 0:
        return 0.0 if np.var(y_pred) > 0 else 1.0
    return float(1.0 - np.var(y_true - y_pred) / var_true)
