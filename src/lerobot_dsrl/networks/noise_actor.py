"""NoiseActor — TanhNormal policy over noise space [-b_W, b_W]."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.distributions import Normal, TransformedDistribution
from torch.distributions.transforms import AffineTransform, TanhTransform


def _build_mlp(in_dim: int, hidden_dims: list[int], use_layer_norm: bool) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        if use_layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(nn.ReLU())
        prev = h
    return nn.Sequential(*layers)


class NoiseActor(nn.Module):
    """Gaussian actor in noise space, squashed by tanh and scaled to [-b_W, b_W]."""

    LOG_STD_MIN = -20.0
    LOG_STD_MAX = 2.0

    def __init__(
        self,
        obs_dim: int,
        noise_dim: int,
        hidden_dims: list[int],
        noise_bound: float = 2.0,
        use_layer_norm: bool = True,
    ):
        super().__init__()
        self.noise_dim = noise_dim
        self.noise_bound = noise_bound

        self.net = _build_mlp(obs_dim, hidden_dims, use_layer_norm)
        self.mean_head = nn.Linear(hidden_dims[-1], noise_dim)
        self.log_std_head = nn.Linear(hidden_dims[-1], noise_dim)

    def forward(self, obs_enc: Tensor) -> tuple[Tensor, Tensor]:
        h = self.net(obs_enc)
        mean = self.mean_head(h)
        log_std = self.log_std_head(h).clamp(self.LOG_STD_MIN, self.LOG_STD_MAX)
        return mean, log_std

    def _make_dist(self, obs_enc: Tensor) -> TransformedDistribution:
        mean, log_std = self.forward(obs_enc)
        base = Normal(mean, log_std.exp())
        return TransformedDistribution(
            base,
            [TanhTransform(cache_size=1), AffineTransform(loc=0.0, scale=self.noise_bound)],
        )

    def sample(self, obs_enc: Tensor, deterministic: bool = False) -> Tensor:
        if deterministic:
            mean, _ = self.forward(obs_enc)
            return torch.tanh(mean) * self.noise_bound
        return self._make_dist(obs_enc).rsample()

    def sample_and_log_prob(self, obs_enc: Tensor) -> tuple[Tensor, Tensor]:
        mean, log_std = self.forward(obs_enc)
        std = log_std.exp()
        base = Normal(mean, std)

        # Reparameterized sample
        x = base.rsample()
        # Tanh squash
        y = torch.tanh(x)
        noise = y * self.noise_bound

        # Log-prob with tanh correction + scale correction
        log_prob = base.log_prob(x)
        log_prob -= torch.log(1 - y.pow(2) + 1e-6)
        log_prob -= math.log(self.noise_bound)
        log_prob = log_prob.sum(dim=-1)

        return noise, log_prob
