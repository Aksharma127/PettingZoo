from __future__ import annotations

from typing import TypedDict

import torch


class RolloutBatch(TypedDict):
    obs: torch.Tensor
    actions: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    log_probs: torch.Tensor


class EvalResult(TypedDict):
    mean_return: float
    per_agent_returns: dict[str, float]
    episode_returns: list[float]


# Algorithm updates return a flat dict; keys differ per algorithm.
LossDict = dict[str, float]
