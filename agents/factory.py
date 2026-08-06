from __future__ import annotations

from omegaconf import DictConfig

from agents.base_agent import BaseAgent
from envs.env_wrapper import MARLEnvWrapper


def make_agent(env: MARLEnvWrapper, cfg: DictConfig) -> BaseAgent:
    """Instantiate the algorithm named in cfg.algorithm.name."""
    # Lazy imports so importing this module doesn't pull in both algorithm modules.
    name = cfg.algorithm.name.lower()
    if name == "ippo":
        from agents.ippo_agent import IPPOAgent
        return IPPOAgent(env, cfg)
    if name == "maddpg":
        from agents.maddpg_agent import MADDPGAgent
        return MADDPGAgent(env, cfg)
    if name == "mappo":
        from agents.mappo_agent import MAPPOAgent
        return MAPPOAgent(env, cfg)
    raise ValueError(
        f"Unknown algorithm {name!r}. Supported values: 'ippo', 'maddpg', 'mappo'."
    )
