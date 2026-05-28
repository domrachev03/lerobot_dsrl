"""DSRLPolicy — noise-space SAC over frozen diffusion policy."""

from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from lerobot_dsrl.configuration_dsrl import DSRLConfig
from lerobot_dsrl.networks.critic import CriticEnsemble
from lerobot_dsrl.networks.encoder import ObsEncoder
from lerobot_dsrl.networks.noise_actor import NoiseActor


class DSRLPolicy(nn.Module):
    """Latent-space SAC that steers a frozen diffusion policy via learned noise."""

    def __init__(self, config: DSRLConfig):
        super().__init__()
        self.config = config

        # Encoder: images + state → flat feature vector
        self.encoder = ObsEncoder(
            state_dim=config.state_dim,
            img_feature_dim=config.img_feature_dim,
            encoder_feature_dim=config.encoder_feature_dim,
            num_cameras=config.num_cameras,
        )
        obs_dim = self.encoder.output_dim

        # Noise actor π^W(s) → w ∈ [-b_W, b_W]^noise_dim
        self.noise_actor = NoiseActor(
            obs_dim=obs_dim,
            noise_dim=config.noise_dim,
            hidden_dims=config.actor_hidden_dims,
            noise_bound=config.noise_bound,
            use_layer_norm=config.actor_use_layer_norm,
        )

        # Critic Q(s, w) ensemble
        self.critic = CriticEnsemble(
            obs_dim=obs_dim,
            action_dim=config.noise_dim,
            hidden_dims=config.critic_hidden_dims,
            num_critics=config.num_critics,
            use_layer_norm=config.critic_use_layer_norm,
        )
        self.critic_target = copy.deepcopy(self.critic)
        for p in self.critic_target.parameters():
            p.requires_grad = False

        # SAC temperature (learnable log α)
        self.log_alpha = nn.Parameter(
            torch.tensor(math.log(config.init_temperature), dtype=torch.float32)
        )
        self.target_entropy = config.target_entropy

        # Cached noise from last select_action call (for replay buffer storage)
        self._last_noise: Tensor | None = None

        # Action queue: generate chunk once, pop one action per call
        from collections import deque
        self._action_queue: deque[Tensor] = deque(maxlen=config.n_action_steps)

        # Frozen diffusion policy (loaded separately, not part of state_dict)
        self.diffusion_policy: nn.Module | None = None
        self._dp_preprocessor = None
        self._dp_postprocessor = None

    @property
    def temperature(self) -> Tensor:
        return self.log_alpha.exp()

    def load_diffusion_policy(self, diffusion_policy: nn.Module, preprocessor=None, postprocessor=None):
        """Attach frozen diffusion policy + its preprocessor for action generation."""
        self.diffusion_policy = diffusion_policy
        for p in self.diffusion_policy.parameters():
            p.requires_grad = False
        self.diffusion_policy.eval()
        self._dp_preprocessor = preprocessor
        self._dp_postprocessor = postprocessor

    def reset(self):
        """Clear action queue (call on episode reset)."""
        self._action_queue.clear()

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        """Actor inference with action chunking queue.

        Generates a full action chunk via frozen DP on first call (or when
        queue is empty), then pops one action per call. Caches noise for
        replay buffer storage.
        """
        if len(self._action_queue) == 0:
            obs_enc = self.encoder(batch)
            noise = self.noise_actor.sample(obs_enc)
            self._last_noise = noise.detach().cpu()

            if self.diffusion_policy is not None:
                full_noise = self._expand_noise(noise)
                dp_batch = self._prepare_dp_batch(batch)
                actions = self.diffusion_policy.diffusion.generate_actions(dp_batch, noise=full_noise)
                if self._dp_postprocessor is not None:
                    actions = self._dp_postprocessor(actions)
                # actions shape: (1, n_action_steps, action_dim) → queue each step
                for t in range(actions.shape[1]):
                    self._action_queue.append(actions[0, t])
            else:
                return noise

        return self._action_queue.popleft()

    def _prepare_dp_batch(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """Reformat + normalize actor observation dict → DP's expected format.

        Applies the frozen DP's preprocessor (ImageNet normalization for images,
        MIN_MAX for state) then reshapes to DP's expected tensor layout.

        DP expects after preprocessing:
          observation.state: (B, n_obs_steps, state_dim)
          observation.images: (B, n_obs_steps, num_cameras, C, H, W)
        """
        # Apply DP's preprocessor (normalize images + state using training stats)
        if self._dp_preprocessor is not None:
            normed = self._dp_preprocessor(batch)
        else:
            normed = batch

        dp_n_obs = self.diffusion_policy.config.n_obs_steps
        _first_img_feat = next(iter(self.diffusion_policy.config.image_features.values()))
        dp_img_h, dp_img_w = _first_img_feat.shape[1:]
        dp_batch: dict[str, Tensor] = {}

        # State: add batch + temporal dims, repeat for n_obs_steps
        state = normed["observation.state"]
        if state.ndim == 1:
            state = state.unsqueeze(0)
        dp_batch["observation.state"] = state.unsqueeze(1).expand(-1, dp_n_obs, -1)

        # Images: stack cameras, resize to DP's training resolution, add temporal dim
        cam_keys = sorted(k for k in normed if k.startswith("observation.images."))
        imgs = []
        for k in cam_keys:
            img = normed[k]
            if img.ndim == 3:
                img = img.unsqueeze(0)
            if img.shape[-2] != dp_img_h or img.shape[-1] != dp_img_w:
                img = F.interpolate(img, size=(dp_img_h, dp_img_w), mode="bilinear", align_corners=False)
            imgs.append(img)
        if imgs:
            stacked = torch.stack(imgs, dim=1)  # (B, num_cams, C, H, W)
            dp_batch["observation.images"] = stacked.unsqueeze(1).expand(
                -1, dp_n_obs, -1, -1, -1, -1
            )

        return dp_batch

    def _encode_obs(self, batch: dict[str, Tensor], prefix: str = "") -> Tensor:
        """Encode observations with optional key prefix (for 'next_' obs)."""
        enc_batch = {}
        for k, v in batch.items():
            if k.startswith(prefix + "observation."):
                enc_batch[k.removeprefix(prefix)] = v
        return self.encoder(enc_batch)

    def _expand_noise(self, noise: Tensor) -> Tensor:
        """Expand single noise vector to full horizon shape for π_dp."""
        if self.config.repeat_noise:
            if noise.ndim == 2:
                return noise.unsqueeze(1).expand(-1, self.config.horizon, -1)
            return noise
        return noise

    def compute_loss_critic(
        self, batch: dict[str, Tensor], return_components: bool = False
    ) -> Tensor | tuple[Tensor, dict]:
        """SAC critic loss in noise space: MSE(Q(s,w), r + γ(1-d)(min_Q_target - α·log_π))."""
        obs_enc = self._encode_obs(batch)
        next_obs_enc = self._encode_obs(batch, prefix="next_")
        noise_taken = batch["noise"]
        rewards = batch["reward"]
        dones = batch["done"]
        if rewards.ndim == 1:
            rewards = rewards.unsqueeze(-1)
        if dones.ndim == 1:
            dones = dones.unsqueeze(-1)

        # Per-transition bootstrap discount γ^m for n-step returns (from actor).
        # Falls back to 1-step γ when not provided.
        discount_n = batch.get("discount_n")
        if discount_n is None:
            discount = self.config.discount
        else:
            discount = discount_n
            if discount.ndim == 1:
                discount = discount.unsqueeze(-1)

        with torch.no_grad():
            next_noise, next_log_prob = self.noise_actor.sample_and_log_prob(next_obs_enc)
            next_q = self.critic_target(next_obs_enc, next_noise)
            next_q_min = next_q.min(dim=0).values
            target_q = rewards + (1 - dones) * discount * (
                next_q_min - self.temperature * next_log_prob.unsqueeze(-1)
            )

        q_preds = self.critic(obs_enc, noise_taken)
        target_expanded = target_q.unsqueeze(0).expand_as(q_preds)
        critic_loss = F.mse_loss(q_preds, target_expanded)

        if return_components:
            info = {
                "q_mean": q_preds.mean().detach(),
                "q_min": q_preds.min().detach(),
                "target_q_mean": target_q.mean().detach(),
            }
            return critic_loss, info
        return critic_loss

    def compute_loss_actor(
        self, batch: dict[str, Tensor], return_components: bool = False
    ) -> Tensor | tuple[Tensor, dict]:
        """SAC actor loss: minimize α·log_π - Q."""
        obs_enc = self._encode_obs(batch)
        noise, log_prob = self.noise_actor.sample_and_log_prob(obs_enc)
        q = self.critic(obs_enc, noise).min(dim=0).values
        actor_loss = (self.temperature.detach() * log_prob.unsqueeze(-1) - q).mean()

        if return_components:
            info = {
                "actor_q": q.mean().detach(),
                "log_prob": log_prob.mean().detach(),
                "entropy": -log_prob.mean().detach(),
            }
            return actor_loss, info
        return actor_loss

    def compute_loss_temperature(
        self, batch: dict[str, Tensor]
    ) -> Tensor:
        """SAC dual gradient on α: -α·(log_π + H_target)."""
        obs_enc = self._encode_obs(batch).detach()
        with torch.no_grad():
            _, log_prob = self.noise_actor.sample_and_log_prob(obs_enc)
        return (-self.log_alpha.exp() * (log_prob + self.target_entropy)).mean()

    def update_target_networks(self):
        tau = self.config.tau
        for p_target, p_online in zip(
            self.critic_target.parameters(), self.critic.parameters()
        ):
            p_target.data.copy_(tau * p_online.data + (1 - tau) * p_target.data)

    def get_optim_params(self) -> dict[str, list]:
        """Return param groups for the learner's optimizer factory."""
        return {
            "actor": list(self.noise_actor.parameters()) + list(self.encoder.parameters()),
            "critic": list(self.critic.parameters()),
        }

    def get_actor_state_dict(self) -> dict[str, dict]:
        """Return state dicts for the learner→actor param push.

        The actor side needs: noise_actor (for select_action), encoder
        (for obs encoding), and critic (for potential logging).
        """
        sd = {}
        sd["noise_actor"] = {k: v.cpu() for k, v in self.noise_actor.state_dict().items()}
        sd["encoder"] = {k: v.cpu() for k, v in self.encoder.state_dict().items()}
        sd["critic"] = {k: v.cpu() for k, v in self.critic.state_dict().items()}
        sd["log_alpha"] = self.log_alpha.detach().cpu()
        return sd

    def save_pretrained(self, save_directory: str):
        """Save DSRL learnable weights (noise actor, encoder, critic, temperature)."""
        import os, safetensors.torch
        os.makedirs(save_directory, exist_ok=True)
        sd = {}
        for k, v in self.noise_actor.state_dict().items():
            sd[f"noise_actor.{k}"] = v
        for k, v in self.encoder.state_dict().items():
            sd[f"encoder.{k}"] = v
        for k, v in self.critic.state_dict().items():
            sd[f"critic.{k}"] = v
        for k, v in self.critic_target.state_dict().items():
            sd[f"critic_target.{k}"] = v
        sd["log_alpha"] = self.log_alpha.data
        safetensors.torch.save_file(sd, os.path.join(save_directory, "model.safetensors"))
        import json
        with open(os.path.join(save_directory, "config.json"), "w") as f:
            json.dump({"type": "dsrl_ext"}, f)

    def load_actor_state_dict(self, state_dict: dict):
        """Load state dicts pushed from learner."""
        if "noise_actor" in state_dict:
            self.noise_actor.load_state_dict(state_dict["noise_actor"])
        if "encoder" in state_dict:
            self.encoder.load_state_dict(state_dict["encoder"])
        if "critic" in state_dict:
            self.critic.load_state_dict(state_dict["critic"])
        if "log_alpha" in state_dict:
            self.log_alpha.data.copy_(state_dict["log_alpha"])
