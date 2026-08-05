from __future__ import annotations

import numpy as np
import torch

from training.types import LossDict, RolloutBatch


class BufferFullError(Exception):
    """Raised when storing into a RolloutBuffer that has not been cleared."""


class RolloutBuffer:
    """
    Fixed-length on-policy buffer for IPPO.

    Collects (obs, action, reward, done, value, log_prob) for a single agent
    over rollout_len steps. When full, GAE advantages are computed in one
    backward pass and the data is returned as tensors for the PPO update.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        rollout_len: int,
        device: torch.device,
    ) -> None:
        self.rollout_len = rollout_len
        self.device      = device
        self._ptr        = 0

        self._obs       = np.zeros((rollout_len, obs_dim), dtype=np.float32)
        self._actions   = np.zeros((rollout_len, act_dim), dtype=np.float32)
        self._rewards   = np.zeros(rollout_len,            dtype=np.float32)
        self._dones     = np.zeros(rollout_len,            dtype=np.float32)
        self._values    = np.zeros(rollout_len,            dtype=np.float32)
        self._log_probs = np.zeros(rollout_len,            dtype=np.float32)

    def store(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        done: float,
        value: float,
        log_prob: float,
    ) -> None:
        if self._ptr >= self.rollout_len:
            raise BufferFullError(
                f"RolloutBuffer capacity ({self.rollout_len} steps) exceeded. "
                "Call get() then clear() before storing more transitions."
            )
        self._obs[self._ptr]       = obs
        self._actions[self._ptr]   = action
        self._rewards[self._ptr]   = reward
        self._dones[self._ptr]     = done
        self._values[self._ptr]    = value
        self._log_probs[self._ptr] = log_prob
        self._ptr += 1

    def is_full(self) -> bool:
        return self._ptr >= self.rollout_len

    def get(self, last_value: float, gamma: float, gae_lambda: float) -> RolloutBatch:
        """
        Compute GAE and return tensors for the PPO update.

        GAE: δₜ = rₜ + γ·Vₜ₊₁·(1-dₜ) - Vₜ
             Âₜ = δₜ + γλ·(1-dₜ)·Âₜ₊₁
        """
        n = self._ptr
        advantages = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(n)):
            next_val = last_value if t == n - 1 else self._values[t + 1]
            delta    = self._rewards[t] + gamma * next_val * (1.0 - self._dones[t]) - self._values[t]
            gae      = delta + gamma * gae_lambda * (1.0 - self._dones[t]) * gae
            advantages[t] = gae

        returns = advantages + self._values[:n]

        def _t(arr: np.ndarray) -> torch.Tensor:
            return torch.FloatTensor(arr).to(self.device)

        return RolloutBatch(
            obs=_t(self._obs[:n]),
            actions=_t(self._actions[:n]),
            advantages=_t(advantages),
            returns=_t(returns),
            log_probs=_t(self._log_probs[:n]),
        )

    def clear(self) -> None:
        self._ptr = 0


class ReplayBuffer:
    """
    Circular joint replay buffer for MADDPG.

    Stores complete multi-agent transitions keyed as '{agent_id}_{field}'.
    Uniform random sampling is used for minibatch construction.
    """

    def __init__(
        self,
        obs_dims: dict[str, int],
        act_dims: dict[str, int],
        agent_ids: list[str],
        capacity: int,
        device: torch.device,
    ) -> None:
        self.agent_ids = agent_ids
        self.capacity  = capacity
        self.device    = device
        self._ptr      = 0
        self._size     = 0

        self._data: dict[str, np.ndarray] = {}
        for a in agent_ids:
            self._data[f"{a}_obs"]      = np.zeros((capacity, obs_dims[a]), dtype=np.float32)
            self._data[f"{a}_actions"]  = np.zeros((capacity, act_dims[a]), dtype=np.float32)
            self._data[f"{a}_rewards"]  = np.zeros((capacity, 1),           dtype=np.float32)
            self._data[f"{a}_next_obs"] = np.zeros((capacity, obs_dims[a]), dtype=np.float32)
            self._data[f"{a}_dones"]    = np.zeros((capacity, 1),           dtype=np.float32)

    def store(
        self,
        obs: dict[str, np.ndarray],
        actions: dict[str, np.ndarray | int | float],
        rewards: dict[str, float],
        next_obs: dict[str, np.ndarray],
        dones: dict[str, bool],
    ) -> None:
        idx = self._ptr
        for a in self.agent_ids:
            self._data[f"{a}_obs"][idx]      = obs[a]
            self._data[f"{a}_actions"][idx]  = np.atleast_1d(actions[a])
            self._data[f"{a}_rewards"][idx]  = rewards[a]
            self._data[f"{a}_next_obs"][idx] = next_obs[a]
            self._data[f"{a}_dones"][idx]    = float(dones[a])
        self._ptr  = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict[str, torch.Tensor]:
        if batch_size > self._size:
            raise ValueError(
                f"batch_size={batch_size} exceeds buffer fill ({self._size}). "
                "Increase warmup_steps or decrease batch_size in config."
            )
        idxs = np.random.randint(0, self._size, size=batch_size)
        return {
            k: torch.FloatTensor(v[idxs]).to(self.device)
            for k, v in self._data.items()
        }

    def __len__(self) -> int:
        return self._size
