from __future__ import annotations

from typing import Final

import torch.nn as nn

_ACTIVATIONS: Final[dict[str, type[nn.Module]]] = {
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "elu":  nn.ELU,
}


def build_mlp(
    in_dim: int,
    out_dim: int,
    *,
    hidden_dim: int,
    n_layers: int,
    activation: str,
) -> nn.Sequential:
    """
    Fully connected MLP with uniform hidden layers.

    Args:
        in_dim:     Input feature dimension.
        out_dim:    Output feature dimension.
        hidden_dim: Width of every hidden layer.
        n_layers:   Number of hidden layers (>= 1).
        activation: Nonlinearity name — 'relu', 'tanh', or 'elu'.
    """
    if n_layers < 1:
        raise ValueError(f"n_layers must be >= 1, got {n_layers}")
    if activation not in _ACTIVATIONS:
        raise ValueError(
            f"activation must be one of {sorted(_ACTIVATIONS)}, got {activation!r}"
        )
    act_cls = _ACTIVATIONS[activation]
    layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), act_cls()]
    for _ in range(n_layers - 1):
        layers += [nn.Linear(hidden_dim, hidden_dim), act_cls()]
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)
