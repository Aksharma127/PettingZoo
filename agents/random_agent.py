from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import DictConfig

from agents.base_agent import BaseAgent
from envs.env_wrapper import MARLEnvWrapper


class RandomAgent(BaseAgent):
    """Uniform-random baseline for sanity-checking infra and establishing reward floors."""

    def __init__(self, env: MARLEnvWrapper, cfg: DictConfig) -> None:
        super().__init__(
            agent_ids=env.agents,
            obs_dims=env.obs_dim,
            act_dims=env.act_dim,
            cfg=cfg,
        )
        self._act_spaces = env.act_spaces

    def select_actions(
        self, obs: dict[str, np.ndarray], explore: bool = True
    ) -> dict[str, Any]:
        return {a: self._act_spaces[a].sample() for a in self.agent_ids}

    def update(self, *args: Any, **kwargs: Any) -> dict[str, float]:
        return {}

    def save(self, path: Path) -> None:
        pass

    def load(self, path: Path) -> None:
        pass
