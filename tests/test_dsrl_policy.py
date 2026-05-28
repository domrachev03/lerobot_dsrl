"""Integration tests for DSRLPolicy — full forward + loss computation."""

import pytest
import torch

from lerobot_dsrl.configuration_dsrl import DSRLConfig
from lerobot_dsrl.modeling_dsrl import DSRLPolicy


@pytest.fixture
def config():
    return DSRLConfig(
        noise_dim=5,
        noise_bound=2.0,
        repeat_noise=True,
        discount=0.97,
        actor_lr=1e-4,
        critic_lr=3e-4,
        num_critics=2,
        critic_hidden_dims=[64, 64],
        actor_hidden_dims=[64, 64],
        encoder_feature_dim=64,
        horizon=16,
        n_action_steps=8,
        state_dim=7,
        image_shape=[3, 128, 128],
        num_cameras=2,
    )


@pytest.fixture
def policy(config):
    return DSRLPolicy(config)


def _make_batch(batch_size=4, state_dim=7, noise_dim=5, device="cpu"):
    return {
        "observation.state": torch.randn(batch_size, state_dim, device=device),
        "observation.images.front": torch.randn(batch_size, 3, 128, 128, device=device),
        "observation.images.wrist": torch.randn(batch_size, 3, 128, 128, device=device),
        "noise": torch.randn(batch_size, noise_dim, device=device).clamp(-2, 2),
        "reward": -torch.ones(batch_size, 1, device=device),
        "done": torch.zeros(batch_size, 1, device=device),
        "next_observation.state": torch.randn(batch_size, state_dim, device=device),
        "next_observation.images.front": torch.randn(batch_size, 3, 128, 128, device=device),
        "next_observation.images.wrist": torch.randn(batch_size, 3, 128, 128, device=device),
    }


class TestDSRLPolicyConstruction:
    def test_creates_components(self, policy):
        assert hasattr(policy, "noise_actor")
        assert hasattr(policy, "critic")
        assert hasattr(policy, "critic_target")
        assert hasattr(policy, "encoder")
        assert hasattr(policy, "log_alpha")

    def test_critic_target_frozen(self, policy):
        for p in policy.critic_target.parameters():
            assert not p.requires_grad


class TestCriticLoss:
    def test_returns_scalar(self, policy):
        batch = _make_batch()
        loss = policy.compute_loss_critic(batch)
        assert loss.shape == ()
        assert loss.item() >= 0

    def test_gradient_flows_to_critic(self, policy):
        batch = _make_batch()
        loss = policy.compute_loss_critic(batch)
        loss.backward()
        for name, p in policy.critic.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"No grad for critic param {name}"

    def test_no_gradient_to_actor(self, policy):
        batch = _make_batch()
        loss = policy.compute_loss_critic(batch)
        loss.backward()
        for p in policy.noise_actor.parameters():
            assert p.grad is None or p.grad.abs().sum() == 0

    def test_no_gradient_to_target(self, policy):
        batch = _make_batch()
        loss = policy.compute_loss_critic(batch)
        loss.backward()
        for p in policy.critic_target.parameters():
            assert p.grad is None


class TestActorLoss:
    def test_returns_scalar(self, policy):
        batch = _make_batch()
        loss = policy.compute_loss_actor(batch)
        assert loss.shape == ()

    def test_gradient_flows_to_actor(self, policy):
        batch = _make_batch()
        loss = policy.compute_loss_actor(batch)
        loss.backward()
        for name, p in policy.noise_actor.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"No grad for actor param {name}"


class TestTemperatureLoss:
    def test_returns_scalar(self, policy):
        batch = _make_batch()
        loss = policy.compute_loss_temperature(batch)
        assert loss.shape == ()

    def test_gradient_flows_to_log_alpha(self, policy):
        batch = _make_batch()
        loss = policy.compute_loss_temperature(batch)
        loss.backward()
        assert policy.log_alpha.grad is not None


class TestTargetNetworkUpdate:
    def test_polyak_moves_target(self, policy):
        old_params = [p.clone() for p in policy.critic_target.parameters()]
        # Perturb online critic
        for p in policy.critic.parameters():
            p.data += 1.0
        policy.update_target_networks()
        for p_old, p_new in zip(old_params, policy.critic_target.parameters()):
            assert not torch.allclose(p_old, p_new)

    def test_polyak_rate(self, policy):
        tau = policy.config.tau
        old_target = [p.clone() for p in policy.critic_target.parameters()]
        old_online = [p.clone() for p in policy.critic.parameters()]
        # Perturb
        for p in policy.critic.parameters():
            p.data += 1.0
        policy.update_target_networks()
        for p_old_t, p_old_o, p_new_t, p_online in zip(
            old_target, old_online, policy.critic_target.parameters(), policy.critic.parameters()
        ):
            expected = tau * p_online.data + (1 - tau) * p_old_t
            assert torch.allclose(p_new_t, expected, atol=1e-6)


class TestNoiseToAction:
    def test_noise_repeat_shape(self, policy, config):
        """Single noise vector repeated across horizon → correct shape for π_dp."""
        noise = torch.randn(4, config.noise_dim)
        full_noise = policy._expand_noise(noise)
        assert full_noise.shape == (4, config.horizon, config.noise_dim)
        # All timesteps should have same noise
        assert torch.allclose(full_noise[:, 0], full_noise[:, 7])

    def test_full_noise_passthrough(self, config):
        """When repeat_noise=False, noise already has full shape."""
        config.repeat_noise = False
        policy = DSRLPolicy(config)
        noise = torch.randn(4, config.horizon, config.noise_dim)
        full_noise = policy._expand_noise(noise)
        assert torch.allclose(noise, full_noise)
