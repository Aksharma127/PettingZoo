from __future__ import annotations

import torch
import torch.nn as nn
from omegaconf import DictConfig

from networks.mlp import build_mlp


class SharedEncoder(nn.Module):
    """
    Shared MLP observation encoder for homogeneous agents.

    When agents have identical observation spaces, routing all of them through
    the same weights cuts parameter count and acts as an implicit regulariser.
    Use this as a preprocessing head before per-agent actor/critic heads.

    Extension point for learned communication (CommNet, TarMAC): replace
    the forward pass with a message-passing round between agents.

    Args:
        input_dim:  Raw observation dimension.
        cfg:        Network config block.
        output_dim: Latent size. Defaults to cfg.network.hidden_dim.
    """

    def __init__(
        self,
        input_dim: int,
        cfg: DictConfig,
        output_dim: int | None = None,
    ) -> None:
        super().__init__()
        hidden_dim: int = cfg.network.hidden_dim
        out_dim = output_dim or hidden_dim
        self.net = build_mlp(
            input_dim, out_dim,
            hidden_dim=hidden_dim,
            n_layers=cfg.network.num_hidden_layers,
            activation=cfg.network.activation,
        )
        self.output_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
