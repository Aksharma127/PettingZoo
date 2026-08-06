from __future__ import annotations

from typing import Any

import numpy as np
from pettingzoo import AECEnv


class MARLEnvWrapper:
    """
    Translates PettingZoo's AEC (Agent-Environment-Cycle) API into a
    synchronous round-based interface expected by MARL algorithms.

    PettingZoo steps one agent per call; this wrapper batches a full
    round so callers receive complete joint transitions — all agents
    act once before any agent acts again.

    Attributes:
        env:        Raw PettingZoo AEC env.
        agents:     Agent IDs from possible_agents (constant across episodes).
        n_agents:   Number of agents.
        obs_spaces: Per-agent observation spaces.
        act_spaces: Per-agent action spaces.
    """

    def __init__(self, env: AECEnv) -> None:
        self.env = env
        self.env.reset()  # populates possible_agents before first use

        self.agents:     list[str] = list(self.env.possible_agents)
        self.n_agents:   int       = len(self.agents)
        self.obs_spaces            = {a: self.env.observation_space(a) for a in self.agents}
        self.act_spaces            = {a: self.env.action_space(a)      for a in self.agents}

    def reset(self, seed: int | None = None) -> dict[str, np.ndarray]:
        self.env.reset(seed=seed)
        return {a: self._observe(a) for a in self.agents}

    def step(
        self, actions: dict[str, Any]
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict],
    ]:
        rewards:      dict[str, float] = {a: 0.0   for a in self.agents}
        terminations: dict[str, bool]  = {a: False for a in self.agents}
        truncations:  dict[str, bool]  = {a: False for a in self.agents}
        infos:        dict[str, dict]  = {a: {}    for a in self.agents}

        # AEC steps one agent per call; iterate through the full round.
        for agent in self.env.agent_iter():
            _, reward, terminated, truncated, info = self.env.last()
            if terminated or truncated:
                self.env.step(None)
            else:
                action = actions.get(agent)
                if action is None:
                    action = self.env.action_space(agent).sample()
                self.env.step(action)

            rewards[agent]      = reward
            terminations[agent] = terminated
            truncations[agent]  = truncated
            infos[agent]        = info

        return (
            {a: self._observe(a) for a in self.agents},
            rewards, terminations, truncations, infos,
        )

    def _observe(self, agent: str) -> np.ndarray:
        obs = self.env.observe(agent)
        if obs is None:
            # Some PettingZoo envs return None for done agents.
            return np.zeros(self.obs_spaces[agent].shape, dtype=np.float32)
        return np.asarray(obs, dtype=np.float32)

    def sample_actions(self) -> dict[str, Any]:
        return {a: self.env.action_space(a).sample() for a in self.agents}

    def close(self) -> None:
        self.env.close()

    @property
    def obs_dim(self) -> dict[str, int]:
        return {a: int(np.prod(self.obs_spaces[a].shape)) for a in self.agents}

    @property
    def act_dim(self) -> dict[str, int]:
        return {
            a: int(space.n) if hasattr(space, "n") else int(np.prod(space.shape))
            for a, space in self.act_spaces.items()
        }

    def __repr__(self) -> str:
        return f"MARLEnvWrapper(n_agents={self.n_agents}, agents={self.agents})"
