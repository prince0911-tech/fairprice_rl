"""Tests for the PPO-Lagrangian agent."""

import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from fairprice_rl.agent import PPOLagrangianAgent, RolloutBuffer


class TestAgentInitialization:
    """Test agent creation."""

    def test_agent_creates_successfully(self, agent):
        assert agent is not None
        assert agent.actor_critic is not None
        assert agent.constraint_critic is not None

    def test_initial_lambda(self, agent, config):
        expected = config["agent"]["lagrangian"]["initial_lambda"]
        assert agent.lagrange_lambda == pytest.approx(expected)


class TestActionSelection:
    """Test action selection."""

    def test_select_action_returns_valid_shape(self, agent, config):
        obs_dim = config["environment"]["num_products"] * 7
        obs = np.random.randn(obs_dim).astype(np.float32)
        action, log_prob, value, constraint_value = agent.select_action(obs)

        assert action.shape == (config["environment"]["num_products"],)
        assert isinstance(log_prob, float)
        assert isinstance(value, float)
        assert isinstance(constraint_value, float)

    def test_select_action_within_bounds(self, agent, config):
        obs_dim = config["environment"]["num_products"] * 7
        obs = np.random.randn(obs_dim).astype(np.float32)
        action, _, _, _ = agent.select_action(obs)

        assert np.all(action >= 0.5)
        assert np.all(action <= 3.0)


class TestUpdate:
    """Test PPO update."""

    def test_single_update_runs(self, agent, config):
        obs_dim = config["environment"]["num_products"] * 7
        action_dim = config["environment"]["num_products"]

        # Fill buffer with some data
        for _ in range(16):
            state = np.random.randn(obs_dim).astype(np.float32)
            action = np.random.uniform(0.5, 3.0, action_dim).astype(np.float32)
            agent.buffer.add(
                state=state,
                action=action,
                reward=np.random.randn(),
                constraint_cost=abs(np.random.randn()) * 0.1,
                log_prob=-1.0,
                value=0.0,
                constraint_value=0.0,
                done=False,
            )

        stats = agent.update()
        assert "policy_loss" in stats
        assert "value_loss" in stats
        assert "lagrange_lambda" in stats
        assert "avg_constraint_cost" in stats

    def test_lambda_increases_on_constraint_violation(self, agent, config):
        obs_dim = config["environment"]["num_products"] * 7
        action_dim = config["environment"]["num_products"]
        initial_lambda = agent.lagrange_lambda

        # Fill buffer with high constraint costs (above budget)
        for _ in range(16):
            state = np.random.randn(obs_dim).astype(np.float32)
            action = np.random.uniform(0.5, 3.0, action_dim).astype(np.float32)
            agent.buffer.add(
                state=state,
                action=action,
                reward=1.0,
                constraint_cost=0.5,  # Well above budget of 0.05
                log_prob=-1.0,
                value=0.0,
                constraint_value=0.0,
                done=False,
            )

        agent.update()
        # Lambda should increase because avg cost (0.5) > budget (0.05)
        assert agent.lagrange_lambda > initial_lambda

    def test_lambda_decreases_when_under_budget(self, agent, config):
        obs_dim = config["environment"]["num_products"] * 7
        action_dim = config["environment"]["num_products"]

        # Set lambda high first
        agent.lagrange_lambda = 5.0

        # Fill buffer with zero constraint costs (well under budget)
        for _ in range(16):
            state = np.random.randn(obs_dim).astype(np.float32)
            action = np.random.uniform(0.5, 3.0, action_dim).astype(np.float32)
            agent.buffer.add(
                state=state,
                action=action,
                reward=1.0,
                constraint_cost=0.0,  # Under budget
                log_prob=-1.0,
                value=0.0,
                constraint_value=0.0,
                done=False,
            )

        agent.update()
        # Lambda should decrease because avg cost (0.0) < budget (0.05)
        assert agent.lagrange_lambda < 5.0


class TestSaveLoad:
    """Test checkpoint save/load."""

    def test_save_load_roundtrip(self, agent, config):
        obs_dim = config["environment"]["num_products"] * 7
        obs = np.random.randn(obs_dim).astype(np.float32)
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(agent.device)

        with torch.no_grad():
            dist_before, value_before = agent.actor_critic(obs_tensor)
            constraint_before = agent.constraint_critic(obs_tensor)
        lambda_before = agent.lagrange_lambda

        test_dir = Path("test_artifacts") / "save_load_roundtrip"
        test_dir.mkdir(parents=True, exist_ok=True)
        path = test_dir / "test_model.pt"

        try:
            agent.save(path)

            # Create new agent and load
            new_agent = PPOLagrangianAgent(
                config, obs_dim, config["environment"]["num_products"]
            )
            new_agent.load(path)

            with torch.no_grad():
                dist_after, value_after = new_agent.actor_critic(obs_tensor)
                constraint_after = new_agent.constraint_critic(obs_tensor)

            assert np.allclose(
                dist_before.mean.cpu().numpy(),
                dist_after.mean.cpu().numpy(),
                atol=1e-5,
            )
            assert value_after.item() == pytest.approx(value_before.item())
            assert constraint_after.item() == pytest.approx(constraint_before.item())
            assert new_agent.lagrange_lambda == pytest.approx(lambda_before)
        finally:
            if test_dir.exists():
                shutil.rmtree(test_dir, ignore_errors=True)


class TestRolloutBuffer:
    """Test rollout buffer."""

    def test_buffer_add_and_length(self):
        buf = RolloutBuffer()
        assert len(buf) == 0

        buf.add(
            state=np.zeros(10),
            action=np.zeros(5),
            reward=1.0,
            constraint_cost=0.0,
            log_prob=-0.5,
            value=0.5,
            constraint_value=0.1,
            done=False,
        )
        assert len(buf) == 1

    def test_buffer_clear(self):
        buf = RolloutBuffer()
        for _ in range(5):
            buf.add(
                state=np.zeros(10),
                action=np.zeros(5),
                reward=1.0,
                constraint_cost=0.0,
                log_prob=-0.5,
                value=0.5,
                constraint_value=0.1,
                done=False,
            )
        assert len(buf) == 5
        buf.clear()
        assert len(buf) == 0
