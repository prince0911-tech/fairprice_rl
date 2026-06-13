"""Neural network models for PPO-Lagrangian agent."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


def _init_weights(module: nn.Module, gain: float = np.sqrt(2)) -> None:
    """Apply orthogonal initialization."""
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class ActorCritic(nn.Module):
    """Actor-Critic network with shared backbone.

    Actor outputs mean and log_std for a Gaussian policy over price multipliers.
    Critic outputs a scalar value estimate for the reward.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: list[int] | None = None,
        action_low: float = 0.5,
        action_high: float = 3.0,
    ):
        super().__init__()
        hidden_sizes = hidden_sizes or [256, 256, 128]
        self.action_low = action_low
        self.action_high = action_high
        self.action_dim = action_dim

        # Shared feature extractor
        layers: list[nn.Module] = []
        prev_size = obs_dim
        for h in hidden_sizes[:-1]:
            layers.append(nn.Linear(prev_size, h))
            layers.append(nn.Tanh())
            prev_size = h
        self.shared = nn.Sequential(*layers)

        last_hidden = hidden_sizes[-1]

        # Actor head
        self.actor_hidden = nn.Sequential(
            nn.Linear(prev_size, last_hidden),
            nn.Tanh(),
        )
        self.actor_mean = nn.Linear(last_hidden, action_dim)
        self.actor_log_std = nn.Parameter(torch.zeros(action_dim))

        # Critic head
        self.critic_hidden = nn.Sequential(
            nn.Linear(prev_size, last_hidden),
            nn.Tanh(),
        )
        self.critic_out = nn.Linear(last_hidden, 1)

        # Initialize weights
        self.shared.apply(lambda m: _init_weights(m, gain=np.sqrt(2)))
        self.actor_hidden.apply(lambda m: _init_weights(m, gain=np.sqrt(2)))
        _init_weights(self.actor_mean, gain=0.01)
        self.critic_hidden.apply(lambda m: _init_weights(m, gain=np.sqrt(2)))
        _init_weights(self.critic_out, gain=1.0)

    def forward(self, obs: torch.Tensor) -> tuple[Normal, torch.Tensor]:
        """Forward pass returning action distribution and value estimate."""
        shared_features = self.shared(obs)

        # Actor
        actor_features = self.actor_hidden(shared_features)
        action_mean = self.actor_mean(actor_features)
        # Map mean to action range using sigmoid
        action_mean = self.action_low + (self.action_high - self.action_low) * torch.sigmoid(
            action_mean
        )
        action_std = torch.exp(self.actor_log_std.clamp(-5, 2)).expand_as(action_mean)
        dist = Normal(action_mean, action_std)

        # Critic
        critic_features = self.critic_hidden(shared_features)
        value = self.critic_out(critic_features).squeeze(-1)

        return dist, value

    def get_action_and_value(
        self, obs: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get action, log probability, entropy, and value."""
        dist, value = self.forward(obs)
        if action is None:
            action = dist.sample()
        action = action.clamp(self.action_low, self.action_high)
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return action, log_prob, entropy, value


class ConstraintCritic(nn.Module):
    """Separate value head for estimating constraint cost-to-go.

    This network estimates the expected cumulative constraint cost,
    used for computing the constraint advantage in PPO-Lagrangian.
    """

    def __init__(self, obs_dim: int, hidden_sizes: list[int] | None = None):
        super().__init__()
        hidden_sizes = hidden_sizes or [256, 256, 128]

        layers: list[nn.Module] = []
        prev_size = obs_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(prev_size, h))
            layers.append(nn.Tanh())
            prev_size = h
        layers.append(nn.Linear(prev_size, 1))
        self.network = nn.Sequential(*layers)
        self.network.apply(lambda m: _init_weights(m, gain=np.sqrt(2)))
        # Re-init last layer with gain=1
        _init_weights(self.network[-1], gain=1.0)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Estimate constraint cost value."""
        return self.network(obs).squeeze(-1)
