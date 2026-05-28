"""Tests for NoiseActor — TanhNormal policy over noise space."""

import pytest
import torch

from lerobot_dsrl.networks.noise_actor import NoiseActor


@pytest.fixture
def actor():
    return NoiseActor(
        obs_dim=128,
        noise_dim=5,
        hidden_dims=[64, 64],
        noise_bound=2.0,
        use_layer_norm=True,
    )


@pytest.fixture
def obs_enc():
    return torch.randn(4, 128)


class TestNoiseActorForward:
    def test_output_shapes(self, actor, obs_enc):
        mean, log_std = actor(obs_enc)
        assert mean.shape == (4, 5)
        assert log_std.shape == (4, 5)

    def test_log_std_clamped(self, actor, obs_enc):
        _, log_std = actor(obs_enc)
        assert log_std.min() >= -20.0
        assert log_std.max() <= 2.0


class TestNoiseActorSample:
    def test_sample_shape(self, actor, obs_enc):
        noise = actor.sample(obs_enc)
        assert noise.shape == (4, 5)

    def test_sample_within_bounds(self, actor, obs_enc):
        for _ in range(10):
            noise = actor.sample(obs_enc)
            assert noise.min() >= -2.0 - 1e-6
            assert noise.max() <= 2.0 + 1e-6

    def test_sample_and_log_prob_shape(self, actor, obs_enc):
        noise, log_prob = actor.sample_and_log_prob(obs_enc)
        assert noise.shape == (4, 5)
        assert log_prob.shape == (4,)

    def test_log_prob_finite(self, actor, obs_enc):
        _, log_prob = actor.sample_and_log_prob(obs_enc)
        assert torch.isfinite(log_prob).all()

    def test_deterministic_mode(self, actor, obs_enc):
        noise1 = actor.sample(obs_enc, deterministic=True)
        noise2 = actor.sample(obs_enc, deterministic=True)
        assert torch.allclose(noise1, noise2)

    def test_stochastic_different_samples(self, actor, obs_enc):
        noise1 = actor.sample(obs_enc)
        noise2 = actor.sample(obs_enc)
        # Overwhelmingly likely to differ
        assert not torch.allclose(noise1, noise2)


class TestNoiseActorGradient:
    def test_reparameterization_gradient(self, actor, obs_enc):
        """Verify gradient flows through sample (reparam trick)."""
        obs_enc.requires_grad_(True)
        noise, log_prob = actor.sample_and_log_prob(obs_enc)
        loss = (noise.sum() + log_prob.sum())
        loss.backward()
        assert obs_enc.grad is not None
        assert obs_enc.grad.abs().sum() > 0

    def test_actor_params_receive_grad(self, actor, obs_enc):
        noise, log_prob = actor.sample_and_log_prob(obs_enc)
        loss = -noise.mean()
        loss.backward()
        for name, p in actor.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"No grad for {name}"
