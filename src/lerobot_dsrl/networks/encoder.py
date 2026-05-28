"""ObsEncoder — frozen visual features + state projection for DSRL."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class SimpleImageEncoder(nn.Module):
    """Small 4-layer CNN (matches DSRL paper's 'small' encoder)."""

    def __init__(self, out_dim: int = 64):
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(32, out_dim)

    def forward(self, x: Tensor) -> Tensor:
        h = self.convs(x)
        h = self.pool(h).flatten(1)
        return self.fc(h)


class ObsEncoder(nn.Module):
    """Encode observations for DSRL critic/actor input.

    Uses a simple CNN per camera (frozen or trainable) + state projection.
    Can optionally accept a pre-trained RGB encoder from the diffusion policy.
    """

    def __init__(
        self,
        state_dim: int,
        img_feature_dim: int = 64,
        encoder_feature_dim: int = 128,
        num_cameras: int = 2,
        rgb_encoder: nn.Module | None = None,
    ):
        super().__init__()

        if rgb_encoder is not None:
            self.rgb_encoder = rgb_encoder
        else:
            self.rgb_encoder = SimpleImageEncoder(out_dim=img_feature_dim)

        for p in self.rgb_encoder.parameters():
            p.requires_grad = False

        self.state_proj = nn.Linear(state_dim, encoder_feature_dim)
        self.img_proj = nn.Linear(img_feature_dim * num_cameras, encoder_feature_dim)
        self.num_cameras = num_cameras
        self._img_feature_dim = img_feature_dim

    @property
    def output_dim(self) -> int:
        return self.state_proj.out_features + self.img_proj.out_features

    def forward(self, batch: dict[str, Tensor]) -> Tensor:
        state = batch["observation.state"]
        if state.ndim == 1:
            state = state.unsqueeze(0)
        if state.ndim == 3:
            state = state[:, -1]  # take last obs step

        img_keys = sorted(k for k in batch if k.startswith("observation.images."))
        img_feats = []
        for key in img_keys:
            img = batch[key]
            if img.ndim == 3:
                img = img.unsqueeze(0)
            if img.ndim == 5:
                img = img[:, -1]  # last obs step
            with torch.no_grad():
                feat = self.rgb_encoder(img)
            img_feats.append(feat)

        img_cat = torch.cat(img_feats, dim=-1)
        img_enc = self.img_proj(img_cat)
        state_enc = self.state_proj(state)

        return torch.cat([img_enc, state_enc], dim=-1)
