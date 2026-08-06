from __future__ import annotations

from pathlib import Path

import numpy as np
from omegaconf import DictConfig
from tqdm import tqdm

from agents.base_agent import BaseAgent
from agents.protocols import OffPolicyAgent, OnPolicyAgent
from envs.env_wrapper import MARLEnvWrapper
from evaluation.evaluator import Evaluator
from training.logger import Logger


class Runner:
    """
    Algorithm-agnostic training loop.

    Drives episode collection, update scheduling, evaluation, and checkpointing.
    All algorithm-specific logic is delegated to the agent via the BaseAgent
    interface; scheduling differences (rollout-based vs step-based) are handled
    through the OnPolicyAgent / OffPolicyAgent protocols.
    """

    def __init__(
        self,
        env: MARLEnvWrapper,
        agent: BaseAgent,
        cfg: DictConfig,
        logger: Logger,
    ) -> None:
        self.env       = env
        self.agent     = agent
        self.cfg       = cfg
        self.logger    = logger
        self.evaluator = Evaluator(env, agent, cfg)

        self._best_eval_return = -float("inf")
        self._ckpt_dir = Path(cfg.logging.log_dir) / "checkpoints"
        self._ckpt_dir.mkdir(parents=True, exist_ok=True)
        self._global_step = 0

    def run(self) -> None:
        try:
            self._loop()
        finally:
            # Guaranteed flush even on KeyboardInterrupt or unhandled exceptions.
            self.logger.close()

    def _loop(self) -> None:
        cfg_train = self.cfg.training
        alg       = self.cfg.algorithm

        is_on_policy  = isinstance(self.agent, OnPolicyAgent)
        is_off_policy = isinstance(self.agent, OffPolicyAgent)

        for episode in tqdm(range(1, cfg_train.num_episodes + 1), desc="Training"):
            obs = self.env.reset(seed=cfg_train.seed + episode)
            ep_rewards = {a: 0.0 for a in self.env.agents}

            if is_off_policy:
                self.agent.reset_noise()  # type: ignore[union-attr]

            done = False
            loss: dict[str, float] = {}
            while not done:
                actions  = self.agent.select_actions(obs, explore=True)
                next_obs, rewards, terminations, truncations, _ = self.env.step(actions)
                dones    = {a: terminations[a] or truncations[a] for a in self.env.agents}
                done     = all(dones.values())

                for a in self.env.agents:
                    ep_rewards[a] += rewards[a]

                self.agent.store_transition(obs, actions, rewards, next_obs, dones)
                obs = next_obs
                self._global_step += 1

                if is_on_policy and self.agent.buffers_ready():  # type: ignore[union-attr]
                    loss = self.agent.update()
                    self.logger.log({f"train/{k}": v for k, v in loss.items()}, episode)

                if is_off_policy:
                    warmup = getattr(alg, "warmup_steps", 1000)
                    every  = getattr(alg, "update_every", 100)
                    if self._global_step > warmup and self._global_step % every == 0:
                        for _ in range(getattr(alg, "num_updates", 1)):
                            loss = self.agent.update()
                        if loss:
                            self.logger.log({f"train/{k}": v for k, v in loss.items()}, episode)

            mean_return = float(np.mean(list(ep_rewards.values())))
            self.logger.log({"train/episode_return": mean_return}, episode)

            if episode % cfg_train.eval_interval == 0:
                eval_return = self.evaluator.evaluate(n_episodes=5)
                self.logger.log({"eval/mean_return": eval_return}, episode)
                if eval_return > self._best_eval_return:
                    self._best_eval_return = eval_return
                    self.agent.save(self._ckpt_dir / "best")

            if episode % cfg_train.save_interval == 0:
                self.agent.save(self._ckpt_dir / f"ep_{episode:06d}")
