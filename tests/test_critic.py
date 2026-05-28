"""Tests for CriticEnsemble — Q(s, w) in noise space."""

import pytest
import torch

from lerobot_dsrl.networks.critic import CriticEnsemble


@pytest.fixture
def critic():
    return CriticEnsemble(
        obs_dim=128,
        action_dim=5,
        hidden_dims=[64, 64],
        num_critics=3,
        use_layer_norm=True,
    )


@pytest.fixture
def inputs():
    obs = torch.randn(4, 128)
    action = torch.randn(4, 5)
    return obs, action


class TestCriticForward:
    def test_output_shape(self, critic, inputs):
        obs, action = inputs
        q_values = critic(obs, action)
        # (num_critics, batch, 1)
        assert q_values.shape == (3, 4, 1)

    def test_different_critics_different_values(self, critic, inputs):
        obs, action = inputs
        q_values = critic(obs, action)
        # Each critic should produce different Q-values (different weights)
        assert not torch.allclose(q_values[0], q_values[1])


class TestCriticMinQ:
    def test_min_q_shape(self, critic, inputs):
        obs, action = inputs
        q_values = critic(obs, action)
        min_q = q_values.min(dim=0).values
        assert min_q.shape == (4, 1)

    def test_min_q_conservative(self, critic, inputs):
        obs, action = inputs
        q_values = critic(obs, action)
        min_q = q_values.min(dim=0).values
        mean_q = q_values.mean(dim=0)
        # min <= mean always
        assert (min_q <= mean_q + 1e-6).all()


class TestCriticGradient:
    def test_gradient_wrt_action(self, critic, inputs):
        obs, action = inputs
        action.requires_grad_(True)
        q = critic(obs, action).mean()
        q.backward()
        assert action.grad is not None
        assert action.grad.abs().sum() > 0

    def test_gradient_wrt_obs(self, critic, inputs):
        obs, action = inputs
        obs.requires_grad_(True)
        q = critic(obs, action).mean()
        q.backward()
        assert obs.grad is not None


class TestCriticTargetCopy:
    def test_target_copy_same_output(self, critic, inputs):
        import copy
        target = copy.deepcopy(critic)
        obs, action = inputs
        q_orig = critic(obs, action)
        q_target = target(obs, action)
        assert torch.allclose(q_orig, q_target)

    def test_polyak_update(self, critic, inputs):
        import copy
        target = copy.deepcopy(critic)
        obs, action = inputs

        # Perturb critic params
        for p in critic.parameters():
            p.data += 0.1

        # Polyak update
        tau = 0.005
        for p_target, p_online in zip(target.parameters(), critic.parameters()):
            p_target.data.copy_(tau * p_online.data + (1 - tau) * p_target.data)

        q_online = critic(obs, action)
        q_target = target(obs, action)
        # Target should be close to old values, not new
        assert not torch.allclose(q_online, q_target, atol=0.01)
