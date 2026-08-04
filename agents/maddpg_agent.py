from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from omegaconf import DictConfig

from agents.base_agent import BaseAgent
from envs.env_wrapper import MARLEnvWrapper
from networks.actor import Actor
from networks.critic import CentralizedCritic
from training.buffer import ReplayBuffer
from training.types import LossDict


class OUNoise:
    """
    Ornstein-Uhlenbeck process for temporally correlated exploration noise.

    The mean-reverting drift keeps noise from wandering too far from zero,
    producing smoother trajectories than i.i.d. Gaussian in continuous spaces.
    """

    def __init__(self, size: int, theta: float = 0.15, sigma: float = 0.2) -> None:
        self._mu    = np.zeros(size, dtype=np.float32)
        self._theta = theta
        self._sigma = sigma
        self._state = self._mu.copy()

    def reset(self) -> None:
        self._state = self._mu.copy()

    def sample(self) -> np.ndarray:
        dx = self._theta * (self._mu - self._state) + self._sigma * np.random.randn(len(self._state))
        self._state = self._state + dx
        return self._state.copy()


def _polyak(source: nn.Module, target: nn.Module, tau: float) -> None:
    for src_p, tgt_p in zip(source.parameters(), target.parameters()):
        tgt_p.data.copy_(tau * src_p.data + (1.0 - tau) * tgt_p.data)


class MADDPGAgent(BaseAgent):
    """
    Multi-Agent DDPG with centralized critics (CTDE).

    Actors execute using only local obs oᵢ; critics train on the full
    joint (o, a) tuple. Because the critic always sees the complete state,
    its TD target stays consistent even as other agents' policies change —
    this is what makes CTDE more stable than independent learning.

    Critic: L(φᵢ) = E[(rᵢ + γ·Q'(o', a') - Q(o, a))²]
    Actor:  J(θᵢ) = -E[Qᵢ(o, [πᵢ(oᵢ), a₋ᵢ])]

    Reference: Lowe et al. (2017) https://arxiv.org/abs/1706.02275
    """

    def __init__(self, env: MARLEnvWrapper, cfg: DictConfig) -> None:
        super().__init__(
            agent_ids=env.agents,
            obs_dims=env.obs_dim,
            act_dims=env.act_dim,
            cfg=cfg,
        )
        alg       = cfg.algorithm
        joint_obs = sum(self.obs_dims.values())
        joint_act = sum(self.act_dims.values())

        self.actors:         dict[str, Actor]              = {}
        self.target_actors:  dict[str, Actor]              = {}
        self.critics:        dict[str, CentralizedCritic] = {}
        self.target_critics: dict[str, CentralizedCritic] = {}
        self.actor_opts:     dict[str, optim.Adam]         = {}
        self.critic_opts:    dict[str, optim.Adam]         = {}
        self.noise:          dict[str, OUNoise]            = {}

        for a in self.agent_ids:
            actor  = Actor(self.obs_dims[a], self.act_dims[a], cfg).to(self.device)
            critic = CentralizedCritic(joint_obs, joint_act, cfg).to(self.device)
            self.actors[a]         = actor
            self.target_actors[a]  = copy.deepcopy(actor)
            self.critics[a]        = critic
            self.target_critics[a] = copy.deepcopy(critic)
            self.actor_opts[a]     = optim.Adam(actor.parameters(),  lr=alg.actor_lr)
            self.critic_opts[a]    = optim.Adam(critic.parameters(), lr=alg.critic_lr)
            self.noise[a]          = OUNoise(
                self.act_dims[a], alg.ou_noise_theta, alg.ou_noise_sigma
            )

        self.buffer = ReplayBuffer(
            obs_dims=self.obs_dims,
            act_dims=self.act_dims,
            agent_ids=self.agent_ids,
            capacity=alg.buffer_size,
            device=self.device,
        )
        self._steps = 0

    def select_actions(
        self, obs: dict[str, np.ndarray], explore: bool = True
    ) -> dict[str, Any]:
        actions: dict[str, Any] = {}
        for a in self.agent_ids:
            obs_t = self._obs_to_tensor(obs, a)
            with torch.no_grad():
                action = self.actors[a](obs_t).cpu().numpy().squeeze()
            if explore:
                action = action + self.noise[a].sample()
            actions[a] = np.clip(action, -1.0, 1.0)
        return actions

    def reset_noise(self) -> None:
        for n in self.noise.values():
            n.reset()

    def store_transition(
        self,
        obs: dict[str, np.ndarray],
        actions: dict[str, Any],
        rewards: dict[str, float],
        next_obs: dict[str, np.ndarray],
        dones: dict[str, bool],
    ) -> None:
        self.buffer.store(obs, actions, rewards, next_obs, dones)
        self._steps += 1

    def update(self, *args: Any, **kwargs: Any) -> LossDict:
        alg = self.cfg.algorithm
        if len(self.buffer) < alg.batch_size:
            return {}

        batch          = self.buffer.sample(alg.batch_size)
        joint_obs      = torch.cat([batch[f"{a}_obs"]      for a in self.agent_ids], dim=-1)
        joint_acts     = torch.cat([batch[f"{a}_actions"]  for a in self.agent_ids], dim=-1)
        joint_next_obs = torch.cat([batch[f"{a}_next_obs"] for a in self.agent_ids], dim=-1)

        with torch.no_grad():
            joint_next_acts = torch.cat(
                [self.target_actors[a](batch[f"{a}_next_obs"]) for a in self.agent_ids],
                dim=-1,
            )

        totals: LossDict = {"critic_loss": 0.0, "actor_loss": 0.0}

        for a in self.agent_ids:
            r    = batch[f"{a}_rewards"]
            done = batch[f"{a}_dones"]

            with torch.no_grad():
                target_q = r + alg.gamma * (1.0 - done) * self.target_critics[a](
                    joint_next_obs, joint_next_acts
                )
            current_q   = self.critics[a](joint_obs, joint_acts)
            critic_loss = nn.functional.mse_loss(current_q, target_q)

            if torch.isnan(critic_loss):
                raise RuntimeError(
                    f"NaN critic loss detected for agent {a!r}. "
                    "Check reward magnitude and learning rate."
                )

            self.critic_opts[a].zero_grad()
            critic_loss.backward()
            self.critic_opts[a].step()

            # Actor: replace only agent a's action slot, keep others detached.
            actor_out     = self.actors[a](batch[f"{a}_obs"])
            actions_for_q = torch.cat(
                [
                    actor_out if ag == a else batch[f"{ag}_actions"].detach()
                    for ag in self.agent_ids
                ],
                dim=-1,
            )
            actor_loss = -self.critics[a](joint_obs, actions_for_q).mean()

            self.actor_opts[a].zero_grad()
            actor_loss.backward()
            self.actor_opts[a].step()

            totals["critic_loss"] += critic_loss.item()
            totals["actor_loss"]  += actor_loss.item()

        tau = alg.tau
        for a in self.agent_ids:
            _polyak(self.actors[a],  self.target_actors[a],  tau)
            _polyak(self.critics[a], self.target_critics[a], tau)

        n = len(self.agent_ids)
        return {k: v / n for k, v in totals.items()}

    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        for a in self.agent_ids:
            torch.save(
                {
                    "actor":         self.actors[a].state_dict(),
                    "target_actor":  self.target_actors[a].state_dict(),
                    "critic":        self.critics[a].state_dict(),
                    "target_critic": self.target_critics[a].state_dict(),
                    "actor_opt":     self.actor_opts[a].state_dict(),
                    "critic_opt":    self.critic_opts[a].state_dict(),
                },
                path / f"{a}_maddpg.pt",
            )

    def load(self, path: Path) -> None:
        path = Path(path)
        for a in self.agent_ids:
            # weights_only=True prevents arbitrary code execution via pickle deserialization.
            ckpt = torch.load(
                path / f"{a}_maddpg.pt",
                map_location=self.device,
                weights_only=True,
            )
            self.actors[a].load_state_dict(ckpt["actor"])
            self.target_actors[a].load_state_dict(ckpt["target_actor"])
            self.critics[a].load_state_dict(ckpt["critic"])
            self.target_critics[a].load_state_dict(ckpt["target_critic"])
            self.actor_opts[a].load_state_dict(ckpt["actor_opt"])
            self.critic_opts[a].load_state_dict(ckpt["critic_opt"])
