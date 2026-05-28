"""Tests for DSRLConfig validation."""

import pytest

from lerobot_dsrl.configuration_dsrl import DSRLConfig


class TestDSRLConfigDefaults:
    def test_default_construction(self):
        cfg = DSRLConfig()
        assert cfg.noise_dim == 5
        assert cfg.noise_bound == 2.0
        assert cfg.repeat_noise is True
        assert cfg.discount == 0.97
        assert cfg.num_critics == 2
        assert cfg.utd_ratio == 20
        assert cfg.critic_warmup_steps == 4000

    def test_noise_bound_positive(self):
        with pytest.raises(ValueError, match="noise_bound"):
            DSRLConfig(noise_bound=-1.0)

    def test_noise_dim_positive(self):
        with pytest.raises(ValueError, match="noise_dim"):
            DSRLConfig(noise_dim=0)

    def test_num_critics_positive(self):
        with pytest.raises(ValueError, match="num_critics"):
            DSRLConfig(num_critics=0)

    def test_utd_ratio_positive(self):
        with pytest.raises(ValueError, match="utd_ratio"):
            DSRLConfig(utd_ratio=0)


class TestDSRLConfigOptimizer:
    def test_get_optimizer_preset_keys(self):
        cfg = DSRLConfig()
        preset = cfg.get_optimizer_preset()
        groups = preset.optimizer_groups
        assert "actor" in groups
        assert "critic" in groups
        assert "temperature" in groups

    def test_lr_values(self):
        cfg = DSRLConfig(actor_lr=1e-4, critic_lr=3e-4, temp_lr=3e-4)
        preset = cfg.get_optimizer_preset()
        assert preset.optimizer_groups["actor"]["lr"] == 1e-4
        assert preset.optimizer_groups["critic"]["lr"] == 3e-4
        assert preset.optimizer_groups["temperature"]["lr"] == 3e-4
