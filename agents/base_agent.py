from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig


class BaseAgent(ABC):
    """
    Abstract controller for all agents in a multi-agent environment.

    Each concrete subclass owns networks and update logic for one algorithm.
    The interface is the minimum surface needed by Runner and Evaluator;
    algorithm-specific methods (e.g. buffers_ready, reset_noise) are
    declared on the OnPolicyAgent / OffPolicyAgent protocols in agents/protocols.py.
    """

    def __init__(
        self,
        agent_ids: list[str],
        obs_dims: dict[str, int],
        act_dims: dict[str, int],
        cfg: DictConfig,
    ) -> None:
        if not agent_ids:
            raise ValueError("agent_ids must be non-empty")
        self.agent_ids = agent_ids
        self.obs_dims  = obs_dims
        self.act_dims  = act_dims
        self.cfg       = cfg
        self.device    = torch.device(cfg.training.device)

    @abstractmethod
    def select_actions(
        self, obs: dict[str, np.ndarray], explore: bool = True
    ) -> dict[str, Any]:
        """Return a joint action dict given current observations."""
        ...

    @abstractmethod
    def update(self, *args: Any, **kwargs: Any) -> dict[str, float]:
        """Run one learning step; return a {metric: value} loss dict."""
        ...

    @abstractmethod
    def save(self, path: Path) -> None:
        """Write all network weights and optimiser states to path/."""
        ...

    @abstractmethod
    def load(self, path: Path) -> None:
        """Restore network weights and optimiser states from path/."""
        ...

    def _obs_to_tensor(self, obs: dict[str, np.ndarray], agent_id: str) -> torch.Tensor:
        return torch.FloatTensor(obs[agent_id]).unsqueeze(0).to(self.device)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(n_agents={len(self.agent_ids)}, device={self.device})"
