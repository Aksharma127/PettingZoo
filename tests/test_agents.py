"""
tests/test_agents.py
─────────────────────
Unit tests for RandomAgent, IPPOAgent, and MADDPGAgent.

Tests verify:
  • Agents produce correctly shaped actions
  • IPPOAgent can store transitions, fill its buffer, and run an update
  • MADDPGAgent can store transitions into the joint replay buffer
  • save/load round-trip (using tmp_path fixture)

Run with: pytest tests/test_agents.py -v
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.random_agent import RandomAgent
from agents.ippo_agent import IPPOAgent
from agents.maddpg_agent import MADDPGAgent
from envs.env_registry import make_env


# ── Shared fixtures ───────────────────────────────────────────────────

@pytest.fixture(scope="module")
def ippo_cfg():
    base = OmegaConf.load(Path(__file__).parents[1] / "configs" / "default.yaml")
    exp  = OmegaConf.load(Path(__file__).parents[1] / "configs" / "ippo_spread.yaml")
    return OmegaConf.merge(base, exp)


@pytest.fixture(scope="module")
def maddpg_cfg():
    base = OmegaConf.load(Path(__file__).parents[1] / "configs" / "default.yaml")
    exp  = OmegaConf.load(Path(__file__).parents[1] / "configs" / "maddpg_spread.yaml")
    return OmegaConf.merge(base, exp)


@pytest.fixture
def ippo_env(ippo_cfg):
    env = make_env(ippo_cfg)
    yield env
    env.close()


@pytest.fixture
def maddpg_env(maddpg_cfg):
    env = make_env(maddpg_cfg)
    yield env
    env.close()


# ── RandomAgent ───────────────────────────────────────────────────────

class TestRandomAgent:
    def test_action_keys_match_agents(self, ippo_env, ippo_cfg):
        agent = RandomAgent(ippo_env, ippo_cfg)
        obs   = ippo_env.reset(seed=0)
        acts  = agent.select_actions(obs)
        assert set(acts.keys()) == set(ippo_env.agents)

    def test_update_returns_empty(self, ippo_env, ippo_cfg):
        agent = RandomAgent(ippo_env, ippo_cfg)
        assert agent.update() == {}


# ── IPPOAgent ─────────────────────────────────────────────────────────

class TestIPPOAgent:
    def test_creates_networks(self, ippo_env, ippo_cfg):
        agent = IPPOAgent(ippo_env, ippo_cfg)
        for a in ippo_env.agents:
            assert a in agent.actors
            assert a in agent.critics

    def test_select_actions_shape(self, ippo_env, ippo_cfg):
        agent = IPPOAgent(ippo_env, ippo_cfg)
        obs   = ippo_env.reset(seed=0)
        acts  = agent.select_actions(obs)
        assert set(acts.keys()) == set(ippo_env.agents)
        for a, action in acts.items():
            # Discrete: should be an int or 0-dim
            assert isinstance(action, (int, np.integer)), f"Expected int for {a}, got {type(action)}"

    def test_buffer_fills_and_updates(self, ippo_env, ippo_cfg):
        """Fill the rollout buffer and verify update runs without error."""
        agent = IPPOAgent(ippo_env, ippo_cfg)
        obs   = ippo_env.reset(seed=0)
        rollout_len = ippo_cfg.algorithm.rollout_len

        steps = 0
        while not agent.buffers_ready():
            acts = agent.select_actions(obs, explore=True)
            next_obs, rews, terms, truncs, _ = ippo_env.step(acts)
            dones = {a: terms[a] or truncs[a] for a in ippo_env.agents}
            agent.store_transition(obs, acts, rews, next_obs, dones)
            obs = next_obs
            steps += 1
            if steps > rollout_len * 2:
                break  # safety

        assert agent.buffers_ready()
        losses = agent.update()
        assert "policy_loss" in losses
        assert "value_loss"  in losses

    def test_save_load_roundtrip(self, ippo_env, ippo_cfg, tmp_path):
        agent = IPPOAgent(ippo_env, ippo_cfg)
        agent.save(tmp_path / "ckpt")

        # Change weights to verify load restores them
        for a in ippo_env.agents:
            for p in agent.actors[a].parameters():
                p.data.fill_(0.0)

        agent.load(tmp_path / "ckpt")

        # Weights should no longer be all-zero
        for a in ippo_env.agents:
            params = list(agent.actors[a].parameters())
            assert not all(p.data.sum().item() == 0.0 for p in params)


# ── MADDPGAgent ───────────────────────────────────────────────────────

class TestMADDPGAgent:
    def test_creates_networks(self, maddpg_env, maddpg_cfg):
        agent = MADDPGAgent(maddpg_env, maddpg_cfg)
        for a in maddpg_env.agents:
            assert a in agent.actors
            assert a in agent.critics
            assert a in agent.target_actors
            assert a in agent.target_critics

    def test_select_actions_continuous(self, maddpg_env, maddpg_cfg):
        agent = MADDPGAgent(maddpg_env, maddpg_cfg)
        obs   = maddpg_env.reset(seed=0)
        acts  = agent.select_actions(obs)
        assert set(acts.keys()) == set(maddpg_env.agents)
        for a, action in acts.items():
            act = np.atleast_1d(action)
            # Continuous: values should be in [-1, 1] (after clip)
            assert act.ndim >= 1
            assert np.all(act >= -1.0) and np.all(act <= 1.0)

    def test_store_increments_buffer(self, maddpg_env, maddpg_cfg):
        agent = MADDPGAgent(maddpg_env, maddpg_cfg)
        obs   = maddpg_env.reset(seed=0)
        acts  = agent.select_actions(obs, explore=False)
        next_obs, rews, terms, truncs, _ = maddpg_env.step(acts)
        dones = {a: terms[a] or truncs[a] for a in maddpg_env.agents}
        agent.store_transition(obs, acts, rews, next_obs, dones)
        assert len(agent.buffer) == 1

    def test_update_returns_empty_before_warmup(self, maddpg_env, maddpg_cfg):
        agent = MADDPGAgent(maddpg_env, maddpg_cfg)
        # Buffer is empty — update should return {}
        result = agent.update()
        assert result == {}

    def test_save_load_roundtrip(self, maddpg_env, maddpg_cfg, tmp_path):
        agent = MADDPGAgent(maddpg_env, maddpg_cfg)
        agent.save(tmp_path / "ckpt")

        for a in maddpg_env.agents:
            for p in agent.actors[a].parameters():
                p.data.fill_(0.0)

        agent.load(tmp_path / "ckpt")
        for a in maddpg_env.agents:
            params = list(agent.actors[a].parameters())
            assert not all(p.data.sum().item() == 0.0 for p in params)
