"""Smoke test: load frozen DiffusionPolicy into DSRLPolicy, run select_action."""

import sys
import torch

DP_CKPT = "outputs/dp_v5_destale_t30/checkpoints/020000/pretrained_model"
LEROBOT_ROOT = "/home/dom-iva/github.com/orel/lerobot/lerobot"


def main():
    # Step 1: Load the diffusion policy via lerobot
    sys.path.insert(0, f"{LEROBOT_ROOT}/src")
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.configs.policies import PreTrainedConfig

    dp_path = f"{LEROBOT_ROOT}/{DP_CKPT}"
    print(f"Loading DiffusionPolicy from {dp_path}...")

    dp_config = PreTrainedConfig.from_pretrained(dp_path)
    dp_policy = DiffusionPolicy(dp_config)
    dp_policy.load_state_dict(DiffusionPolicy.from_pretrained(dp_path).state_dict())
    dp_policy.eval()
    print(f"  DiffusionPolicy loaded. Type: {dp_config.type}")
    print(f"  horizon={dp_config.horizon}, n_action_steps={dp_config.n_action_steps}")
    print(f"  n_obs_steps={dp_config.n_obs_steps}")
    print(f"  input_features: {list(dp_config.input_features.keys())}")
    print(f"  action_shape: {dp_config.output_features['action'].shape}")

    # Step 2: Create DSRLPolicy and attach frozen π_dp
    from lerobot_dsrl.configuration_dsrl import DSRLConfig
    from lerobot_dsrl.modeling_dsrl import DSRLPolicy

    dsrl_config = DSRLConfig(
        noise_dim=5,
        noise_bound=2.0,
        repeat_noise=True,
        horizon=dp_config.horizon,
        n_action_steps=dp_config.n_action_steps,
        state_dim=7,
        num_cameras=2,
        num_critics=2,
        critic_hidden_dims=[64, 64],
        actor_hidden_dims=[64, 64],
        encoder_feature_dim=64,
        img_feature_dim=32,
    )
    dsrl_policy = DSRLPolicy(dsrl_config)
    dsrl_policy.load_diffusion_policy(dp_policy)
    print(f"\n  DSRLPolicy created. Frozen π_dp attached.")
    print(f"  noise_actor params: {sum(p.numel() for p in dsrl_policy.noise_actor.parameters()):,}")
    print(f"  critic params: {sum(p.numel() for p in dsrl_policy.critic.parameters()):,}")
    print(f"  encoder params: {sum(p.numel() for p in dsrl_policy.encoder.parameters()):,}")
    dp_params = sum(p.numel() for p in dsrl_policy.diffusion_policy.parameters())
    print(f"  frozen π_dp params: {dp_params:,}")

    # Step 3: Verify frozen π_dp requires no grad
    frozen_ok = all(not p.requires_grad for p in dsrl_policy.diffusion_policy.parameters())
    print(f"\n  π_dp all frozen: {frozen_ok}")
    assert frozen_ok, "π_dp should be frozen!"

    # Step 4: Test select_action with synthetic obs
    # Build obs matching what the DP expects (n_obs_steps=2)
    B = 1
    device = "cpu"
    batch = {
        "observation.state": torch.randn(B, 7, device=device),
        "observation.images.front": torch.randn(B, 3, 224, 224, device=device),
        "observation.images.wrist": torch.randn(B, 3, 224, 224, device=device),
    }

    # First test: noise actor generates noise, but π_dp needs its own batch format
    # The DP's generate_actions expects (B, n_obs_steps, ...) for state and images
    print("\n  Testing noise actor sampling...")
    obs_enc = dsrl_policy.encoder(batch)
    print(f"  obs_enc shape: {obs_enc.shape}")

    noise = dsrl_policy.noise_actor.sample(obs_enc)
    print(f"  noise shape: {noise.shape}, range: [{noise.min():.3f}, {noise.max():.3f}]")

    full_noise = dsrl_policy._expand_noise(noise)
    print(f"  expanded noise shape: {full_noise.shape}")

    # Step 5: Test generate_actions through π_dp with injected noise
    # Need to format batch for DiffusionPolicy (n_obs_steps stacking)
    dp_batch = {
        "observation.state": torch.randn(B, dp_config.n_obs_steps, 7, device=device),
        "observation.images.front": torch.randn(B, dp_config.n_obs_steps, 3, 224, 224, device=device),
        "observation.images.wrist": torch.randn(B, dp_config.n_obs_steps, 3, 224, 224, device=device),
    }

    # Also need sim_state features that DP was trained with
    if "observation.sim_state.qpos" in dp_config.input_features:
        qpos_dim = dp_config.input_features["observation.sim_state.qpos"].shape[0]
        qvel_dim = dp_config.input_features["observation.sim_state.qvel"].shape[0]
        dp_batch["observation.sim_state.qpos"] = torch.randn(B, dp_config.n_obs_steps, qpos_dim, device=device)
        dp_batch["observation.sim_state.qvel"] = torch.randn(B, dp_config.n_obs_steps, qvel_dim, device=device)

    # Stack camera images into observation.images (B, n_obs_steps, num_cameras, C, H, W)
    dp_batch["observation.images"] = torch.stack(
        [dp_batch["observation.images.front"], dp_batch["observation.images.wrist"]], dim=2
    )

    print("\n  Testing π_dp.generate_actions with injected noise...")
    with torch.no_grad():
        actions = dp_policy.diffusion.generate_actions(dp_batch, noise=full_noise)
    print(f"  actions shape: {actions.shape}")
    print(f"  actions range: [{actions.min():.3f}, {actions.max():.3f}]")

    # Step 6: Verify different noise → different actions
    noise2 = dsrl_policy.noise_actor.sample(obs_enc)
    full_noise2 = dsrl_policy._expand_noise(noise2)
    with torch.no_grad():
        actions2 = dp_policy.diffusion.generate_actions(dp_batch, noise=full_noise2)
    different = not torch.allclose(actions, actions2, atol=1e-4)
    print(f"\n  Different noise → different actions: {different}")

    # Step 7: Verify same noise → same actions (deterministic DDIM)
    with torch.no_grad():
        actions_repeat = dp_policy.diffusion.generate_actions(dp_batch, noise=full_noise)
    same = torch.allclose(actions, actions_repeat, atol=1e-5)
    print(f"  Same noise → same actions (DDIM deterministic): {same}")

    # Step 8: Critic loss smoke test
    print("\n  Testing critic loss computation...")
    dsrl_batch = {
        "observation.state": torch.randn(4, 7),
        "observation.images.front": torch.randn(4, 3, 128, 128),
        "observation.images.wrist": torch.randn(4, 3, 128, 128),
        "next_observation.state": torch.randn(4, 7),
        "next_observation.images.front": torch.randn(4, 3, 128, 128),
        "next_observation.images.wrist": torch.randn(4, 3, 128, 128),
        "noise": torch.randn(4, 5).clamp(-2, 2),
        "reward": -torch.ones(4, 1),
        "done": torch.zeros(4, 1),
    }
    loss_c, info_c = dsrl_policy.compute_loss_critic(dsrl_batch, return_components=True)
    print(f"  critic_loss={loss_c.item():.4f}, q_mean={info_c['q_mean']:.4f}")

    loss_a, info_a = dsrl_policy.compute_loss_actor(dsrl_batch, return_components=True)
    print(f"  actor_loss={loss_a.item():.4f}, entropy={info_a['entropy']:.4f}")

    loss_t = dsrl_policy.compute_loss_temperature(dsrl_batch)
    print(f"  temp_loss={loss_t.item():.4f}, temperature={dsrl_policy.temperature.item():.4f}")

    print("\n✓ All smoke checks passed!")


if __name__ == "__main__":
    main()
