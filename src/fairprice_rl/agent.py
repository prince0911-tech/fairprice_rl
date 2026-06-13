"""PPO-Lagrangian agent for constrained dynamic pricing."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from fairprice_rl.models import ActorCritic, ConstraintCritic


@dataclass
class RolloutBuffer:
    """Stores rollout data for PPO updates."""

    states: list[np.ndarray] = field(default_factory=list)
    actions: list[np.ndarray] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    constraint_costs: list[float] = field(default_factory=list)
    log_probs: list[float] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    constraint_values: list[float] = field(default_factory=list)
    dones: list[bool] = field(default_factory=list)

    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        constraint_cost: float,
        log_prob: float,
        value: float,
        constraint_value: float,
        done: bool,
    ) -> None:
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.constraint_costs.append(constraint_cost)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.constraint_values.append(constraint_value)
        self.dones.append(done)

    def clear(self) -> None:
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.constraint_costs.clear()
        self.log_probs.clear()
        self.values.clear()
        self.constraint_values.clear()
        self.dones.clear()

    def __len__(self) -> int:
        return len(self.states)


def _compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_value: float,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Generalized Advantage Estimation."""
    n = len(rewards)
    advantages = np.zeros(n, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(n)):
        if t == n - 1:
            next_value = last_value
            next_non_terminal = 1.0 - float(dones[t])
        else:
            next_value = values[t + 1]
            next_non_terminal = 1.0 - float(dones[t])
        delta = rewards[t] + gamma * next_value * next_non_terminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns


class PPOLagrangianAgent:
    """PPO-Lagrangian agent for constrained reinforcement learning.

    Uses a Lagrangian multiplier to enforce fairness constraints
    as a soft penalty in the policy objective.
    """

    def __init__(self, config: dict, obs_dim: int, action_dim: int):
        self.config = config
        agent_cfg = config["agent"]
        lag_cfg = agent_cfg["lagrangian"]
        fairness_cfg = config["fairness"]

        self.gamma = agent_cfg["gamma"]
        self.gae_lambda = agent_cfg["gae_lambda"]
        self.clip_epsilon = agent_cfg["clip_epsilon"]
        self.entropy_coef = agent_cfg["entropy_coef"]
        self.value_coef = agent_cfg["value_coef"]
        self.max_grad_norm = agent_cfg["max_grad_norm"]
        self.ppo_epochs = agent_cfg["ppo_epochs"]
        self.batch_size = agent_cfg["batch_size"]

        # Lagrangian parameters
        self.lagrange_lambda = lag_cfg["initial_lambda"]
        self.lambda_lr = lag_cfg["lambda_lr"]
        self.lambda_max = lag_cfg["lambda_max"]
        self.fairness_budget = fairness_cfg["fairness_budget"]

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Networks
        hidden_sizes = agent_cfg["hidden_sizes"]
        self.actor_critic = ActorCritic(
            obs_dim, action_dim, hidden_sizes
        ).to(self.device)
        self.constraint_critic = ConstraintCritic(
            obs_dim, hidden_sizes
        ).to(self.device)

        # Optimizers
        self.optimizer = torch.optim.Adam(
            self.actor_critic.parameters(), lr=agent_cfg["learning_rate"], eps=1e-5
        )
        self.constraint_optimizer = torch.optim.Adam(
            self.constraint_critic.parameters(), lr=agent_cfg["learning_rate"], eps=1e-5
        )

        self.buffer = RolloutBuffer()
        self._update_count = 0

    def select_action(
        self, state: np.ndarray
    ) -> tuple[np.ndarray, float, float, float]:
        """Select action given current state.

        Returns:
            action, log_prob, value, constraint_value
        """
        with torch.no_grad():
            obs = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            action, log_prob, _, value = self.actor_critic.get_action_and_value(obs)
            constraint_value = self.constraint_critic(obs)

        return (
            action.squeeze(0).cpu().numpy(),
            log_prob.item(),
            value.item(),
            constraint_value.item(),
        )

    def update(self) -> dict[str, float]:
        """Perform PPO-Lagrangian update using collected rollout data."""
        if len(self.buffer) == 0:
            return {}

        # Convert buffer to arrays
        states = np.array(self.buffer.states, dtype=np.float32)
        actions = np.array(self.buffer.actions, dtype=np.float32)
        rewards = np.array(self.buffer.rewards, dtype=np.float32)
        constraint_costs = np.array(self.buffer.constraint_costs, dtype=np.float32)
        old_log_probs = np.array(self.buffer.log_probs, dtype=np.float32)
        values = np.array(self.buffer.values, dtype=np.float32)
        constraint_values = np.array(self.buffer.constraint_values, dtype=np.float32)
        dones = np.array(self.buffer.dones, dtype=np.float32)

        # Compute last values for GAE
        with torch.no_grad():
            last_obs = torch.FloatTensor(states[-1]).unsqueeze(0).to(self.device)
            _, last_value = self.actor_critic(last_obs)
            last_constraint_value = self.constraint_critic(last_obs)

        # Compute GAE for reward
        reward_advantages, reward_returns = _compute_gae(
            rewards, values, dones, last_value.item(), self.gamma, self.gae_lambda
        )

        # Compute GAE for constraint cost
        cost_advantages, cost_returns = _compute_gae(
            constraint_costs, constraint_values, dones,
            last_constraint_value.item(), self.gamma, self.gae_lambda,
        )

        # Normalize reward advantages
        reward_advantages = (
            (reward_advantages - reward_advantages.mean())
            / (reward_advantages.std() + 1e-8)
        )

        # Convert to tensors
        t_states = torch.FloatTensor(states).to(self.device)
        t_actions = torch.FloatTensor(actions).to(self.device)
        t_old_log_probs = torch.FloatTensor(old_log_probs).to(self.device)
        t_reward_advantages = torch.FloatTensor(reward_advantages).to(self.device)
        t_cost_advantages = torch.FloatTensor(cost_advantages).to(self.device)
        t_reward_returns = torch.FloatTensor(reward_returns).to(self.device)
        t_cost_returns = torch.FloatTensor(cost_returns).to(self.device)

        n = len(states)
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_constraint_loss = 0.0
        total_entropy = 0.0
        num_batches = 0

        for _ in range(self.ppo_epochs):
            indices = np.random.permutation(n)
            for start in range(0, n, self.batch_size):
                end = min(start + self.batch_size, n)
                batch_idx = indices[start:end]

                b_states = t_states[batch_idx]
                b_actions = t_actions[batch_idx]
                b_old_log_probs = t_old_log_probs[batch_idx]
                b_reward_adv = t_reward_advantages[batch_idx]
                b_cost_adv = t_cost_advantages[batch_idx]
                b_reward_ret = t_reward_returns[batch_idx]
                b_cost_ret = t_cost_returns[batch_idx]

                # Forward pass
                _, new_log_probs, entropy, new_values = (
                    self.actor_critic.get_action_and_value(b_states, b_actions)
                )
                new_constraint_values = self.constraint_critic(b_states)

                # PPO clipped objective
                ratio = torch.exp(new_log_probs - b_old_log_probs)
                surr1 = ratio * b_reward_adv
                surr2 = (
                    torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon)
                    * b_reward_adv
                )
                policy_reward_loss = -torch.min(surr1, surr2).mean()

                # Constraint policy loss (Lagrangian term)
                surr1_c = ratio * b_cost_adv
                surr2_c = (
                    torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon)
                    * b_cost_adv
                )
                policy_cost_loss = torch.max(surr1_c, surr2_c).mean()

                # Combined policy loss: reward objective - lambda * constraint
                policy_loss = (
                    policy_reward_loss
                    + self.lagrange_lambda * policy_cost_loss
                    - self.entropy_coef * entropy.mean()
                )

                # Value function losses
                value_loss = nn.functional.mse_loss(new_values, b_reward_ret)
                constraint_value_loss = nn.functional.mse_loss(
                    new_constraint_values, b_cost_ret
                )

                # Update actor-critic
                total_loss = policy_loss + self.value_coef * value_loss
                self.optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(
                    self.actor_critic.parameters(), self.max_grad_norm
                )
                self.optimizer.step()

                # Update constraint critic
                self.constraint_optimizer.zero_grad()
                constraint_value_loss.backward()
                nn.utils.clip_grad_norm_(
                    self.constraint_critic.parameters(), self.max_grad_norm
                )
                self.constraint_optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_constraint_loss += constraint_value_loss.item()
                total_entropy += entropy.mean().item()
                num_batches += 1

        # Update Lagrangian multiplier via dual gradient ascent
        # lambda_{t+1} = max(0, lambda_t + lr_lambda * (J_c - d))
        avg_constraint_cost = float(np.mean(constraint_costs))
        self.lagrange_lambda = max(
            0.0,
            min(
                self.lambda_max,
                self.lagrange_lambda
                + self.lambda_lr * (avg_constraint_cost - self.fairness_budget),
            ),
        )

        self._update_count += 1
        self.buffer.clear()

        return {
            "policy_loss": total_policy_loss / max(num_batches, 1),
            "value_loss": total_value_loss / max(num_batches, 1),
            "constraint_value_loss": total_constraint_loss / max(num_batches, 1),
            "entropy": total_entropy / max(num_batches, 1),
            "lagrange_lambda": self.lagrange_lambda,
            "avg_constraint_cost": avg_constraint_cost,
            "avg_reward": float(np.mean(rewards)),
        }

    def save(self, path: str | Path) -> None:
        """Save agent state to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "actor_critic": self.actor_critic.state_dict(),
                "constraint_critic": self.constraint_critic.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "constraint_optimizer": self.constraint_optimizer.state_dict(),
                "lagrange_lambda": self.lagrange_lambda,
                "update_count": self._update_count,
                "config": self.config,
            },
            path,
        )

    def load(self, path: str | Path) -> None:
        """Load agent state from disk."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.actor_critic.load_state_dict(checkpoint["actor_critic"])
        self.constraint_critic.load_state_dict(checkpoint["constraint_critic"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.constraint_optimizer.load_state_dict(checkpoint["constraint_optimizer"])
        self.lagrange_lambda = checkpoint["lagrange_lambda"]
        self._update_count = checkpoint["update_count"]
