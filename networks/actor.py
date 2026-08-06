from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Categorical
from omegaconf import DictConfig

from networks.mlp import build_mlp


class Actor(nn.Module):
    """Deterministic actor for MADDPG — maps local obs to action in [-1, 1]^act_dim."""

    def __init__(self, obs_dim: int, act_dim: int, cfg: DictConfig) -> None:
        super().__init__()
        self.net = build_mlp(
            obs_dim, act_dim,
            hidden_dim=cfg.network.hidden_dim,
            n_layers=cfg.network.num_hidden_layers,
            activation=cfg.network.activation,
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(obs))


class StochasticActor(nn.Module):
    """
    Categorical actor for IPPO — produces a discrete action distribution.

    Used for action sampling during rollouts and log-prob evaluation during
    the PPO update pass (where we need π_new / π_old ratios).
    """

    def __init__(self, obs_dim: int, act_dim: int, cfg: DictConfig) -> None:
        super().__init__()
        self.net = build_mlp(
            obs_dim, act_dim,
            hidden_dim=cfg.network.hidden_dim,
            n_layers=cfg.network.num_hidden_layers,
            activation=cfg.network.activation,
        )

    def forward(self, obs: torch.Tensor) -> Categorical:
        return Categorical(logits=self.net(obs))

    def get_action(
        self, obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self.forward(obs)
        action = dist.sample()
        return action, dist.log_prob(action), dist.entropy()

    def evaluate_action(
        self, obs: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dist = self.forward(obs)
        return dist.log_prob(action), dist.entropy()
