from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from omegaconf import DictConfig

from agents.base_agent import BaseAgent
from envs.env_wrapper import MARLEnvWrapper
from networks.actor import StochasticActor
from networks.critic import CentralizedVCritic
from training.buffer import RolloutBuffer
from training.types import LossDict


class MAPPOAgent(BaseAgent):
    """
    Multi-Agent PPO (MAPPO) — CTDE algorithm.
    
    Each agent i maintains its own StochasticActor, but they all use a 
    CentralizedVCritic that takes the joint observation of all agents.
    This resolves the non-stationarity issue present in IPPO while 
    maintaining the stable on-policy updates of PPO.
    """

    def __init__(self, env: MARLEnvWrapper, cfg: DictConfig) -> None:
        super().__init__(
            agent_ids=env.agents,
            obs_dims=env.obs_dim,
            act_dims=env.act_dim,
            cfg=cfg,
        )
        alg = cfg.algorithm
        joint_obs_dim = sum(self.obs_dims.values())

        self.actors:     dict[str, StochasticActor] = {}
        self.critics:    dict[str, CentralizedVCritic] = {}
        self.optimisers: dict[str, optim.Adam]      = {}
        self.buffers:    dict[str, RolloutBuffer]   = {}

        for a in self.agent_ids:
            actor  = StochasticActor(self.obs_dims[a], self.act_dims[a], cfg).to(self.device)
            critic = CentralizedVCritic(joint_obs_dim, cfg).to(self.device)
            self.actors[a]     = actor
            self.critics[a]    = critic
            self.optimisers[a] = optim.Adam(
                list(actor.parameters()) + list(critic.parameters()),
                lr=alg.lr,
            )
            self.buffers[a] = RolloutBuffer(
                obs_dim=self.obs_dims[a],
                act_dim=1,
                rollout_len=alg.rollout_len,
                device=self.device,
            )

    def select_actions(
        self, obs: dict[str, np.ndarray], explore: bool = True
    ) -> dict[str, Any]:
        actions: dict[str, Any] = {}
        for a in self.agent_ids:
            obs_t = self._obs_to_tensor(obs, a)
            with torch.no_grad():
                action, _, _ = self.actors[a].get_action(obs_t)
            actions[a] = action.item()
        return actions

    def store_transition(
        self,
        obs: dict[str, np.ndarray],
        actions: dict[str, Any],
        rewards: dict[str, float],
        next_obs: dict[str, np.ndarray],
        dones: dict[str, bool],
    ) -> None:
        
        # Form joint observation
        joint_obs = np.concatenate([obs[ag] for ag in self.agent_ids])
        joint_obs_t = torch.FloatTensor(joint_obs).to(self.device).unsqueeze(0)
        
        for a in self.agent_ids:
            obs_t = torch.FloatTensor(obs[a]).to(self.device).unsqueeze(0)
            with torch.no_grad():
                # Value function uses joint obs
                value = self.critics[a](joint_obs_t).squeeze().item()
                # Actor uses local obs
                _, log_prob, _ = self.actors[a].get_action(obs_t)
            self.buffers[a].store(
                obs=obs[a],
                action=np.array([actions[a]]),
                reward=rewards[a],
                done=float(dones[a]),
                value=value,
                log_prob=log_prob.item(),
            )

    def buffers_ready(self) -> bool:
        return all(buf.is_full() for buf in self.buffers.values())

    def update(self, *args: Any, **kwargs: Any) -> LossDict:
        alg = self.cfg.algorithm
        totals: LossDict = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        # 1. Fetch all batches and form joint_obs_b
        batches = {}
        for a in self.agent_ids:
            batches[a] = self.buffers[a].get(last_value=0.0, gamma=alg.gamma, gae_lambda=alg.gae_lambda)
            
        joint_obs_b = torch.cat([batches[a]["obs"] for a in self.agent_ids], dim=-1)

        # 2. Update each agent
        for a in self.agent_ids:
            batch = batches[a]
            obs_b    = batch["obs"]
            act_b    = batch["actions"].squeeze(-1).long()
            adv_b    = batch["advantages"]
            ret_b    = batch["returns"]
            logp_old = batch["log_probs"]

            adv_b = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)

            actor  = self.actors[a]
            critic = self.critics[a]
            opt    = self.optimisers[a]

            for _ in range(alg.num_epochs):
                idxs = torch.randperm(len(obs_b))
                for start in range(0, len(obs_b), alg.minibatch_size):
                    mb = idxs[start : start + alg.minibatch_size]

                    new_logp, entropy = actor.evaluate_action(obs_b[mb], act_b[mb])
                    ratio  = torch.exp(new_logp - logp_old[mb])
                    p_loss = -torch.min(
                        ratio * adv_b[mb],
                        torch.clamp(ratio, 1 - alg.clip_eps, 1 + alg.clip_eps) * adv_b[mb],
                    ).mean()
                    
                    # Critic is evaluated on the joint observation minibatch
                    v_loss = nn.functional.mse_loss(critic(joint_obs_b[mb]).squeeze(-1), ret_b[mb])
                    
                    loss = p_loss + alg.value_coef * v_loss - alg.entropy_coef * entropy.mean()

                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        list(actor.parameters()) + list(critic.parameters()),
                        alg.max_grad_norm,
                    )
                    opt.step()

                    totals["policy_loss"] += p_loss.item()
                    totals["value_loss"]  += v_loss.item()
                    totals["entropy"]     += entropy.mean().item()

            self.buffers[a].clear()

        n = len(self.agent_ids)
        return {k: v / n for k, v in totals.items()}

    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        for a in self.agent_ids:
            torch.save(
                {
                    "actor":     self.actors[a].state_dict(),
                    "critic":    self.critics[a].state_dict(),
                    "optimiser": self.optimisers[a].state_dict(),
                },
                path / f"{a}_mappo.pt",
            )

    def load(self, path: Path) -> None:
        path = Path(path)
        for a in self.agent_ids:
            ckpt = torch.load(
                path / f"{a}_mappo.pt",
                map_location=self.device,
                weights_only=True,
            )
            self.actors[a].load_state_dict(ckpt["actor"])
            self.critics[a].load_state_dict(ckpt["critic"])
            self.optimisers[a].load_state_dict(ckpt["optimiser"])
