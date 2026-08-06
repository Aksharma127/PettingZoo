from __future__ import annotations

import torch
import torch.nn as nn
from omegaconf import DictConfig

from networks.mlp import build_mlp


class VCritic(nn.Module):
    """Per-agent value function V(oᵢ) → scalar, used by IPPO for GAE."""

    def __init__(self, obs_dim: int, cfg: DictConfig) -> None:
        super().__init__()
        self.net = build_mlp(
            obs_dim, 1,
            hidden_dim=cfg.network.hidden_dim,
            n_layers=cfg.network.num_hidden_layers,
            activation=cfg.network.activation,
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class QCritic(nn.Module):
    """
    Per-agent Q(oᵢ, aᵢ) → scalar.

    Not used by IPPO or MADDPG as shipped; available for SAC / TD3 extensions
    where a per-agent Q-function is preferable to the centralized variant.
    """

    def __init__(self, obs_dim: int, act_dim: int, cfg: DictConfig) -> None:
        super().__init__()
        self.net = build_mlp(
            obs_dim + act_dim, 1,
            hidden_dim=cfg.network.hidden_dim,
            n_layers=cfg.network.num_hidden_layers,
            activation=cfg.network.activation,
        )

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, action], dim=-1))


class CentralizedCritic(nn.Module):
    """
    MADDPG centralized critic — Q(o₁…oₙ, a₁…aₙ) → scalar.

    One instance per agent i. Because the critic sees the full joint
    (obs, action) tuple, its TD target remains consistent even as other
    agents' policies shift during training — this is what CTDE buys.
    """

    def __init__(self, joint_obs_dim: int, joint_act_dim: int, cfg: DictConfig) -> None:
        super().__init__()
        self.net = build_mlp(
            joint_obs_dim + joint_act_dim, 1,
            hidden_dim=cfg.network.hidden_dim,
            n_layers=cfg.network.num_hidden_layers,
            activation=cfg.network.activation,
        )

    def forward(self, joint_obs: torch.Tensor, joint_actions: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([joint_obs, joint_actions], dim=-1))


class CentralizedVCritic(nn.Module):
    """
    MAPPO centralized value critic — V(o₁…oₙ) → scalar.
    
    Takes the concatenated observations of all agents and outputs a single value.
    This provides a CTDE advantage for PPO without requiring continuous actions.
    """

    def __init__(self, joint_obs_dim: int, cfg: DictConfig) -> None:
        super().__init__()
        self.net = build_mlp(
            joint_obs_dim, 1,
            hidden_dim=cfg.network.hidden_dim,
            n_layers=cfg.network.num_hidden_layers,
            activation=cfg.network.activation,
        )

    def forward(self, joint_obs: torch.Tensor) -> torch.Tensor:
        return self.net(joint_obs)

