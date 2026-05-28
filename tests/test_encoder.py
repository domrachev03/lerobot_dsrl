"""Tests for ObsEncoder — frozen visual features + state projection."""

import pytest
import torch
import torch.nn as nn

from lerobot_dsrl.networks.encoder import ObsEncoder


@pytest.fixture
def encoder():
    return ObsEncoder(
        state_dim=7,
        img_feature_dim=64,
        encoder_feature_dim=128,
        num_cameras=2,
    )


def _make_obs(batch_size=4, state_dim=7):
    return {
        "observation.state": torch.randn(batch_size, state_dim),
        "observation.images.front": torch.randn(batch_size, 3, 128, 128),
        "observation.images.wrist": torch.randn(batch_size, 3, 128, 128),
    }


class TestEncoderForward:
    def test_output_shape(self, encoder):
        obs = _make_obs()
        enc = encoder(obs)
        # state_proj(7→128) + img_proj(64*2→128) = 256
        assert enc.shape[0] == 4
        assert enc.shape[1] > 0

    def test_output_finite(self, encoder):
        obs = _make_obs()
        enc = encoder(obs)
        assert torch.isfinite(enc).all()


class TestEncoderFreezeVision:
    def test_vision_params_frozen(self, encoder):
        """RGB encoder weights should not receive gradients."""
        obs = _make_obs()
        enc = encoder(obs)
        loss = enc.sum()
        loss.backward()
        for p in encoder.rgb_encoder.parameters():
            assert p.grad is None or p.grad.abs().sum() == 0

    def test_projection_params_trainable(self, encoder):
        obs = _make_obs()
        enc = encoder(obs)
        loss = enc.sum()
        loss.backward()
        assert encoder.state_proj.weight.grad is not None
        assert encoder.state_proj.weight.grad.abs().sum() > 0
