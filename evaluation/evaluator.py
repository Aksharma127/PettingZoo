from __future__ import annotations

import numpy as np
from omegaconf import DictConfig

from agents.base_agent import BaseAgent
from envs.env_wrapper import MARLEnvWrapper
from training.types import EvalResult


class Evaluator:
    """
    Deterministic policy evaluator.

    Runs episodes with explore=False and aggregates per-agent returns.
    Called periodically by Runner during training, and directly by
    scripts/evaluate.py for post-training analysis.
    """

    def __init__(self, env: MARLEnvWrapper, agent: BaseAgent, cfg: DictConfig) -> None:
        self.env   = env
        self.agent = agent

    def evaluate(self, n_episodes: int = 10, seed_offset: int = 9999) -> float:
        """Mean return averaged over agents and episodes."""
        returns = [
            float(np.mean(list(self._run_episode(seed_offset + ep).values())))
            for ep in range(n_episodes)
        ]
        return float(np.mean(returns))

    def evaluate_verbose(self, n_episodes: int = 5) -> EvalResult:
        """Like evaluate() but returns per-agent breakdowns."""
        per_agent: dict[str, list[float]] = {a: [] for a in self.env.agents}
        ep_returns: list[float] = []

        for ep in range(n_episodes):
            ep_rewards = self._run_episode(10000 + ep)
            for a in self.env.agents:
                per_agent[a].append(ep_rewards[a])
            ep_returns.append(float(np.mean(list(ep_rewards.values()))))

        return EvalResult(
            mean_return=float(np.mean(ep_returns)),
            per_agent_returns={a: float(np.mean(v)) for a, v in per_agent.items()},
            episode_returns=ep_returns,
        )

    def _run_episode(self, seed: int) -> dict[str, float]:
        obs     = self.env.reset(seed=seed)
        rewards = {a: 0.0 for a in self.env.agents}
        done    = False
        while not done:
            actions = self.agent.select_actions(obs, explore=False)
            obs, step_rewards, terminations, truncations, _ = self.env.step(actions)
            done = all(terminations[a] or truncations[a] for a in self.env.agents)
            for a in self.env.agents:
                rewards[a] += step_rewards[a]
        return rewards
