from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class OnPolicyAgent(Protocol):
    """On-policy agents that accumulate a rollout buffer before updating."""

    def buffers_ready(self) -> bool: ...


@runtime_checkable
class OffPolicyAgent(Protocol):
    """Off-policy agents with episode-level exploration noise that must be reset."""

    def reset_noise(self) -> None: ...
