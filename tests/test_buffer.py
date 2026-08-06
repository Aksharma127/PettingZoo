"""
tests/test_buffer.py
─────────────────────
Unit tests for RolloutBuffer and ReplayBuffer.

Run with: pytest tests/test_buffer.py -v
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.buffer import BufferFullError, ReplayBuffer, RolloutBuffer


# ── RolloutBuffer tests ───────────────────────────────────────────────

class TestRolloutBuffer:
    OBS_DIM    = 18
    ACT_DIM    = 1
    ROLLOUT    = 128
    DEVICE     = torch.device("cpu")

    @pytest.fixture
    def buf(self):
        return RolloutBuffer(self.OBS_DIM, self.ACT_DIM, self.ROLLOUT, self.DEVICE)

    def test_stores_and_reports_full(self, buf):
        assert not buf.is_full()
        for _ in range(self.ROLLOUT):
            buf.store(
                obs=np.zeros(self.OBS_DIM),
                action=np.array([0]),
                reward=1.0,
                done=0.0,
                value=0.5,
                log_prob=-0.7,
            )
        assert buf.is_full()

    def test_get_returns_correct_keys(self, buf):
        for _ in range(self.ROLLOUT):
            buf.store(np.zeros(self.OBS_DIM), np.array([0]), 1.0, 0.0, 0.5, -0.7)
        batch = buf.get(last_value=0.0, gamma=0.99, gae_lambda=0.95)
        for key in ["obs", "actions", "advantages", "returns", "log_probs"]:
            assert key in batch
            assert isinstance(batch[key], torch.Tensor)

    def test_advantages_shape(self, buf):
        for _ in range(self.ROLLOUT):
            buf.store(np.zeros(self.OBS_DIM), np.array([0]), 1.0, 0.0, 0.5, -0.7)
        batch = buf.get(last_value=0.0, gamma=0.99, gae_lambda=0.95)
        assert batch["advantages"].shape == (self.ROLLOUT,)

    def test_clear_resets_pointer(self, buf):
        for _ in range(self.ROLLOUT):
            buf.store(np.zeros(self.OBS_DIM), np.array([0]), 0.0, 0.0, 0.0, 0.0)
        buf.get(last_value=0.0, gamma=0.99, gae_lambda=0.95)
        buf.clear()
        assert not buf.is_full()
        assert buf._ptr == 0

    def test_overflow_raises(self, buf):
        for _ in range(self.ROLLOUT):
            buf.store(np.zeros(self.OBS_DIM), np.array([0]), 0.0, 0.0, 0.0, 0.0)
        with pytest.raises(BufferFullError):
            buf.store(np.zeros(self.OBS_DIM), np.array([0]), 0.0, 0.0, 0.0, 0.0)


# ── ReplayBuffer tests ────────────────────────────────────────────────

class TestReplayBuffer:
    AGENTS    = ["agent_0", "agent_1", "agent_2"]
    OBS_DIMS  = {"agent_0": 18, "agent_1": 18, "agent_2": 18}
    ACT_DIMS  = {"agent_0": 5,  "agent_1": 5,  "agent_2": 5}
    CAPACITY  = 1000
    DEVICE    = torch.device("cpu")

    @pytest.fixture
    def buf(self):
        return ReplayBuffer(
            obs_dims=self.OBS_DIMS,
            act_dims=self.ACT_DIMS,
            agent_ids=self.AGENTS,
            capacity=self.CAPACITY,
            device=self.DEVICE,
        )

    def _dummy_transition(self):
        obs      = {a: np.zeros(self.OBS_DIMS[a]) for a in self.AGENTS}
        actions  = {a: np.ones(self.ACT_DIMS[a])  for a in self.AGENTS}
        rewards  = {a: 1.0                          for a in self.AGENTS}
        next_obs = {a: np.ones(self.OBS_DIMS[a])  for a in self.AGENTS}
        dones    = {a: False                        for a in self.AGENTS}
        return obs, actions, rewards, next_obs, dones

    def test_empty_at_init(self, buf):
        assert len(buf) == 0

    def test_store_increments_size(self, buf):
        buf.store(*self._dummy_transition())
        assert len(buf) == 1

    def test_capacity_wraps_around(self, buf):
        for _ in range(self.CAPACITY + 10):
            buf.store(*self._dummy_transition())
        assert len(buf) == self.CAPACITY

    def test_sample_returns_tensors(self, buf):
        for _ in range(100):
            buf.store(*self._dummy_transition())
        batch = buf.sample(32)
        for a in self.AGENTS:
            for suffix in ["_obs", "_actions", "_rewards", "_next_obs", "_dones"]:
                key = f"{a}{suffix}"
                assert key in batch
                assert isinstance(batch[key], torch.Tensor)

    def test_sample_batch_size(self, buf):
        for _ in range(200):
            buf.store(*self._dummy_transition())
        batch = buf.sample(64)
        assert batch["agent_0_obs"].shape == (64, self.OBS_DIMS["agent_0"])
