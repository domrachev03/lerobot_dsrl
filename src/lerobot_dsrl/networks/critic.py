"""CriticEnsemble — K independent Q-networks for DSRL."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def _build_mlp(
    in_dim: int, hidden_dims: list[int], out_dim: int, use_layer_norm: bool
) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        if use_layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(nn.ReLU())
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


class CriticEnsemble(nn.Module):
    """Ensemble of K independent Q(s, w) networks."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: list[int],
        num_critics: int = 2,
        use_layer_norm: bool = True,
    ):
        super().__init__()
        self.num_critics = num_critics
        self.nets = nn.ModuleList(
            [
                _build_mlp(obs_dim + action_dim, hidden_dims, 1, use_layer_norm)
                for _ in range(num_critics)
            ]
        )

    def forward(self, obs_enc: Tensor, action: Tensor) -> Tensor:
        """Return Q-values from all critics.

        Returns: (num_critics, batch, 1)
        """
        x = torch.cat([obs_enc, action], dim=-1)
        return torch.stack([net(x) for net in self.nets], dim=0)
