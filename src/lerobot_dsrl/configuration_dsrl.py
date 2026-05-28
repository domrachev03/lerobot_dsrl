"""DSRLConfig — configuration for DSRL latent-space RL plugin."""

from __future__ import annotations

from dataclasses import dataclass, field

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import NormalizationMode
from lerobot.optim.optimizers import MultiAdamConfig
from lerobot.policies.sac.configuration_sac import ActorLearnerConfig, ConcurrencyConfig
from lerobot.utils.constants import ACTION, OBS_IMAGE, OBS_STATE


@PreTrainedConfig.register_subclass("dsrl_ext")
@dataclass
class DSRLConfig(PreTrainedConfig):
    """DSRL: Steering Diffusion Policy with Latent Space RL.

    Noise-space SAC over a frozen diffusion policy. The actor (π^W)
    outputs noise vectors w ∈ [-b_W, b_W]^d that steer the frozen
    π_dp's denoising process toward high-reward actions.
    """

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.MEAN_STD,
            "STATE": NormalizationMode.MIN_MAX,
            "ENV": NormalizationMode.MIN_MAX,
            "ACTION": NormalizationMode.MIN_MAX,
        }
    )

    dataset_stats: dict[str, dict[str, list[float]]] | None = field(
        default_factory=lambda: {
            OBS_IMAGE: {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
            OBS_STATE: {"min": [0.0, 0.0], "max": [1.0, 1.0]},
            ACTION: {"min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 1.0]},
        }
    )

    # Frozen diffusion policy
    diffusion_pretrained_path: str | None = None
    diffusion_type: str = "diffusion"

    # Demo buffer seeding (pre-fill online buffer with expert transitions, noise=0)
    demo_dataset_repo_id: str | None = None
    demo_n_episodes: int = 25

    # Noise space
    noise_dim: int = 5
    noise_bound: float = 2.0
    repeat_noise: bool = True
    horizon: int = 16
    n_action_steps: int = 8

    # n-step returns (faster credit assignment for sparse terminal rewards)
    n_step: int = 3

    # Observation
    state_dim: int = 7
    image_shape: list[int] = field(default_factory=lambda: [3, 128, 128])
    num_cameras: int = 2

    # SAC
    discount: float = 0.97
    actor_lr: float = 1e-4
    critic_lr: float = 3e-4
    temp_lr: float = 3e-4
    tau: float = 0.005
    target_entropy: float = 0.0
    init_temperature: float = 1.0

    # Critic
    num_critics: int = 2
    critic_hidden_dims: list[int] = field(default_factory=lambda: [512, 512, 512, 512])
    critic_use_layer_norm: bool = True

    # Actor (noise policy)
    actor_hidden_dims: list[int] = field(default_factory=lambda: [512, 512, 512])
    actor_use_layer_norm: bool = True

    # Encoder
    freeze_diffusion_encoder: bool = True
    encoder_feature_dim: int = 128
    img_feature_dim: int = 64
    vision_encoder_name: str | None = None
    freeze_vision_encoder: bool = False
    shared_encoder: bool = False

    # Training
    utd_ratio: int = 20
    critic_warmup_steps: int = 0
    online_steps: int = 100000
    online_buffer_capacity: int = 50000
    offline_buffer_capacity: int = 100000
    online_step_before_learning: int = 500
    grad_clip_norm: float = 5.0
    policy_update_freq: int = 1
    async_prefetch: bool = False
    num_discrete_actions: int | None = None

    # HIL-SERL plumbing
    device: str = "cpu"
    storage_device: str = "cpu"
    actor_learner_config: ActorLearnerConfig = field(default_factory=ActorLearnerConfig)
    concurrency: ConcurrencyConfig = field(default_factory=ConcurrencyConfig)
    use_torch_compile: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.noise_dim <= 0:
            raise ValueError(f"noise_dim must be > 0, got {self.noise_dim}")
        if self.noise_bound <= 0:
            raise ValueError(f"noise_bound must be > 0, got {self.noise_bound}")
        if self.num_critics <= 0:
            raise ValueError(f"num_critics must be > 0, got {self.num_critics}")
        if self.utd_ratio <= 0:
            raise ValueError(f"utd_ratio must be > 0, got {self.utd_ratio}")

    def get_optimizer_preset(self) -> MultiAdamConfig:
        return MultiAdamConfig(
            weight_decay=0.0,
            optimizer_groups={
                "actor": {"lr": self.actor_lr},
                "critic": {"lr": self.critic_lr},
                "temperature": {"lr": self.temp_lr},
            },
        )

    def get_scheduler_preset(self) -> None:
        return None

    def validate_features(self) -> None:
        pass

    @property
    def observation_delta_indices(self) -> list | None:
        return None

    @property
    def action_delta_indices(self) -> list | None:
        return None

    @property
    def reward_delta_indices(self) -> list | None:
        return None
