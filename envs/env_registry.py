from __future__ import annotations

from typing import Any, Final

from omegaconf import DictConfig
from mpe2 import simple_adversary_v3, simple_spread_v3, simple_tag_v3

from envs.env_wrapper import MARLEnvWrapper

_REGISTRY: Final[dict[str, dict[str, Any]]] = {
    "simple_spread_v3": {
        "module":      simple_spread_v3,
        "type":        "cooperative",
        "description": "Agents cover all landmarks without colliding.",
        "n_agents":    3,
    },
    "simple_adversary_v3": {
        "module":      simple_adversary_v3,
        "type":        "mixed",
        "description": "One adversary races to the target; two cooperators try to block it.",
        "n_agents":    3,
    },
    "simple_tag_v3": {
        "module":      simple_tag_v3,
        "type":        "competitive",
        "description": "Three predators chase one prey.",
        "n_agents":    4,
    },
}


def make_env(cfg: DictConfig) -> MARLEnvWrapper:
    """
    Build and wrap the environment specified by cfg.env.name.

    Raises:
        KeyError: environment name is not in the registry.
    """
    name: str = cfg.env.name
    if name not in _REGISTRY:
        raise KeyError(
            f"Environment {name!r} not found in registry. "
            f"Available: {sorted(_REGISTRY)}"
        )
    raw = _REGISTRY[name]["module"].env(
        max_cycles=cfg.env.max_cycles,
        continuous_actions=cfg.env.continuous_actions,
    )
    return MARLEnvWrapper(raw)


def list_envs() -> dict[str, dict[str, Any]]:
    """Return a copy of the registry metadata."""
    return dict(_REGISTRY)
