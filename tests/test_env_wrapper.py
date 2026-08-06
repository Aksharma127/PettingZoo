"""
tests/test_env_wrapper.py
──────────────────────────
Unit tests for MARLEnvWrapper and env_registry.

Run with: pytest tests/test_env_wrapper.py -v
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envs.env_registry import make_env, list_envs
from envs.env_wrapper import MARLEnvWrapper


# ── Fixtures ──────────────────────────────────────────────────────────

@pytest.fixture
def spread_cfg():
    base = OmegaConf.load(Path(__file__).parents[1] / "configs" / "default.yaml")
    exp  = OmegaConf.load(Path(__file__).parents[1] / "configs" / "ippo_spread.yaml")
    return OmegaConf.merge(base, exp)


@pytest.fixture
def spread_env(spread_cfg):
    env = make_env(spread_cfg)
    yield env
    env.close()


# ── Tests ─────────────────────────────────────────────────────────────

def test_registry_lists_envs():
    envs = list_envs()
    assert "simple_spread_v3"    in envs
    assert "simple_adversary_v3" in envs
    assert "simple_tag_v3"       in envs


def test_unknown_env_raises(spread_cfg):
    cfg = OmegaConf.merge(spread_cfg, OmegaConf.create({"env": {"name": "nonexistent_v1"}}))
    with pytest.raises(KeyError, match="not found in registry"):
        make_env(cfg)


def test_env_creates_successfully(spread_env):
    assert isinstance(spread_env, MARLEnvWrapper)
    assert spread_env.n_agents == 3  # simple_spread has 3 agents


def test_reset_returns_obs_per_agent(spread_env):
    obs = spread_env.reset(seed=0)
    assert set(obs.keys()) == set(spread_env.agents)
    for a, o in obs.items():
        assert isinstance(o, np.ndarray)
        assert o.shape == spread_env.obs_spaces[a].shape


def test_step_with_random_actions(spread_env):
    obs = spread_env.reset(seed=0)
    actions = spread_env.sample_actions()
    next_obs, rewards, terminations, truncations, infos = spread_env.step(actions)

    assert set(next_obs.keys())     == set(spread_env.agents)
    assert set(rewards.keys())      == set(spread_env.agents)
    assert set(terminations.keys()) == set(spread_env.agents)
    assert set(truncations.keys())  == set(spread_env.agents)

    for a in spread_env.agents:
        assert isinstance(rewards[a], float)


def test_obs_dim_matches_space(spread_env):
    for a in spread_env.agents:
        expected = int(np.prod(spread_env.obs_spaces[a].shape))
        assert spread_env.obs_dim[a] == expected


def test_act_dim_positive(spread_env):
    for a in spread_env.agents:
        assert spread_env.act_dim[a] > 0


def test_full_episode_runs(spread_env):
    """Run one full episode without error."""
    obs  = spread_env.reset(seed=42)
    done = False
    steps = 0

    while not done and steps < 50:
        actions = spread_env.sample_actions()
        next_obs, _, terminations, truncations, _ = spread_env.step(actions)
        dones = {a: terminations[a] or truncations[a] for a in spread_env.agents}
        done  = all(dones.values())
        obs   = next_obs
        steps += 1

    assert steps > 0, "Episode completed in 0 steps"
