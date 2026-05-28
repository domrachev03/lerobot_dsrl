# DSRL Implementation Design (lerobot_dsrl)

## Architecture Overview

```
lerobot_dsrl/
├── src/lerobot_dsrl/
│   ├── __init__.py
│   ├── configuration_dsrl.py    # DSRLConfig (PreTrainedConfig subclass)
│   ├── modeling_dsrl.py         # DSRLPolicy (nn.Module)
│   ├── networks/
│   │   ├── __init__.py
│   │   ├── noise_actor.py       # NoiseActor (TanhNormal MLP → noise w)
│   │   ├── critic.py            # CriticEnsemble (MLP ensemble, action or noise space)
│   │   └── encoder.py           # ObsEncoder (frozen ResNet18 from π_dp + state proj)
│   └── replay_buffer.py         # (optional — may reuse lerobot's)
├── tests/
│   ├── test_configuration.py
│   ├── test_noise_actor.py
│   ├── test_critic.py
│   ├── test_encoder.py
│   ├── test_dsrl_policy.py      # integration: full forward + loss
│   └── test_learner_integration.py  # smoke test w/ learner.py
├── pyproject.toml
└── README.md
```

## Key Classes

### 1. DSRLConfig

```python
@PreTrainedConfig.register_subclass("dsrl_ext")
@dataclass
class DSRLConfig(PreTrainedConfig):
    # Frozen diffusion policy
    diffusion_pretrained_path: str   # path to frozen π_dp ckpt
    diffusion_type: str = "diffusion"  # lerobot policy type for loading
    
    # Noise space
    noise_dim: int = 5               # = action_dim (per-step noise)
    noise_bound: float = 2.0         # b_W, noise clipped to [-b_W, b_W]
    repeat_noise: bool = True        # repeat single noise across chunk
    
    # SAC
    discount: float = 0.97
    actor_lr: float = 1e-4
    critic_lr: float = 3e-4
    temp_lr: float = 3e-4
    tau: float = 0.005               # Polyak target update
    target_entropy: float = 0.0      # SAC entropy target
    init_temperature: float = 1.0
    
    # Critic
    num_critics: int = 2
    critic_hidden_dims: list[int] = [512, 512, 512, 512]
    critic_use_layer_norm: bool = True
    
    # Actor (noise policy)
    actor_hidden_dims: list[int] = [512, 512, 512]
    actor_use_layer_norm: bool = True
    
    # Encoder
    freeze_diffusion_encoder: bool = True  # freeze ResNet from π_dp
    encoder_feature_dim: int = 256         # projection dim after ResNet
    
    # Training
    utd_ratio: int = 20
    batch_size: int = 256
    critic_warmup_steps: int = 4000
    online_steps: int = 100000
    online_buffer_capacity: int = 50000
    online_step_before_learning: int = 500
    grad_clip_norm: float = 5.0
    
    # Reward
    reward_mode: str = "binary"      # "binary" (paper default)
    
    # HIL-SERL
    actor_learner_config: ActorLearnerConfig
    concurrency: ConcurrencyConfig
```

### 2. DSRLPolicy (core class)

```python
class DSRLPolicy(nn.Module):
    def __init__(self, config: DSRLConfig):
        # Load frozen π_dp
        self.diffusion_policy = load_frozen_diffusion(config.diffusion_pretrained_path)
        
        # Shared encoder (frozen ResNet from π_dp)
        self.encoder = ObsEncoder(self.diffusion_policy, config)
        
        # Noise actor π^W(s) → (μ_w, σ_w) → tanh squash → [-b_W, b_W]
        self.noise_actor = NoiseActor(
            obs_dim=config.encoder_feature_dim + state_dim,
            noise_dim=config.noise_dim,
            hidden_dims=config.actor_hidden_dims,
            noise_bound=config.noise_bound,
        )
        
        # Critic Q(s, w) ensemble
        self.critic = CriticEnsemble(
            obs_dim=config.encoder_feature_dim + state_dim,
            action_dim=config.noise_dim,  # noise space
            hidden_dims=config.critic_hidden_dims,
            num_critics=config.num_critics,
        )
        self.critic_target = deepcopy(self.critic)
        
        # SAC temperature
        self.log_alpha = nn.Parameter(torch.tensor(math.log(config.init_temperature)))
    
    def select_action(self, batch):
        """Actor inference: obs → noise → π_dp(obs, noise) → action."""
        obs_enc = self.encoder(batch)
        noise = self.noise_actor.sample(obs_enc)  # (B, noise_dim)
        
        if self.config.repeat_noise:
            # Repeat across horizon: (B, noise_dim) → (B, horizon, noise_dim)
            full_noise = noise.unsqueeze(1).expand(-1, self.config.horizon, -1)
        else:
            full_noise = noise  # already (B, horizon, noise_dim)
        
        with torch.no_grad():
            actions = self.diffusion_policy.diffusion.generate_actions(
                batch, noise=full_noise
            )
        return actions
    
    def compute_loss_critic(self, batch):
        """Standard SAC critic loss in noise space."""
        obs = batch["obs"]
        noise_taken = batch["noise"]  # noise used in rollout
        rewards = batch["reward"]
        next_obs = batch["next_obs"]
        dones = batch["done"]
        
        obs_enc = self.encoder(obs)
        next_obs_enc = self.encoder(next_obs)
        
        with torch.no_grad():
            next_noise, next_log_prob = self.noise_actor.sample_and_log_prob(next_obs_enc)
            next_q = self.critic_target(next_obs_enc, next_noise)
            next_q_min = next_q.min(dim=0).values
            target_q = rewards + (1 - dones) * self.config.discount * (
                next_q_min - self.temperature * next_log_prob
            )
        
        q_preds = self.critic(obs_enc, noise_taken)  # (num_critics, B, 1)
        critic_loss = F.mse_loss(q_preds, target_q.expand_as(q_preds))
        return critic_loss
    
    def compute_loss_actor(self, batch):
        """SAC actor loss: maximize Q^W - α·log_prob."""
        obs_enc = self.encoder(batch["obs"])
        noise, log_prob = self.noise_actor.sample_and_log_prob(obs_enc)
        q = self.critic(obs_enc, noise).min(dim=0).values
        actor_loss = (self.temperature * log_prob - q).mean()
        return actor_loss
    
    def compute_loss_temperature(self, batch):
        """SAC temperature loss."""
        obs_enc = self.encoder(batch["obs"])
        _, log_prob = self.noise_actor.sample_and_log_prob(obs_enc)
        temp_loss = (-self.log_alpha.exp() * (log_prob + self.target_entropy)).mean()
        return temp_loss
```

### 3. NoiseActor

```python
class NoiseActor(nn.Module):
    """TanhNormal policy over noise space [-b_W, b_W]."""
    def __init__(self, obs_dim, noise_dim, hidden_dims, noise_bound):
        self.net = MLP(obs_dim, hidden_dims, use_layer_norm=True)
        self.mean_head = nn.Linear(hidden_dims[-1], noise_dim)
        self.log_std_head = nn.Linear(hidden_dims[-1], noise_dim)
        self.noise_bound = noise_bound
    
    def forward(self, obs_enc):
        h = self.net(obs_enc)
        mean = self.mean_head(h)
        log_std = self.log_std_head(h).clamp(-20, 2)
        return mean, log_std
    
    def sample_and_log_prob(self, obs_enc):
        mean, log_std = self.forward(obs_enc)
        dist = TanhNormal(mean, log_std.exp(), low=-self.noise_bound, high=self.noise_bound)
        noise = dist.rsample()
        log_prob = dist.log_prob(noise).sum(-1)
        return noise, log_prob
```

### 4. CriticEnsemble

```python
class CriticEnsemble(nn.Module):
    """K independent Q-networks with shared trunk computation."""
    def __init__(self, obs_dim, action_dim, hidden_dims, num_critics):
        self.nets = nn.ModuleList([
            MLP(obs_dim + action_dim, hidden_dims + [1], use_layer_norm=True)
            for _ in range(num_critics)
        ])
    
    def forward(self, obs_enc, action):
        x = torch.cat([obs_enc, action], dim=-1)
        return torch.stack([net(x) for net in self.nets], dim=0)
```

### 5. ObsEncoder

```python
class ObsEncoder(nn.Module):
    """Extract frozen visual features from π_dp's ResNet + project state."""
    def __init__(self, diffusion_policy, config):
        # Steal ResNet from diffusion_policy, freeze it
        self.rgb_encoder = diffusion_policy.diffusion.rgb_encoder
        for p in self.rgb_encoder.parameters():
            p.requires_grad = False
        
        self.state_proj = nn.Linear(state_dim, config.encoder_feature_dim)
        self.img_proj = nn.Linear(img_feature_dim, config.encoder_feature_dim)
    
    def forward(self, batch):
        img_feat = self.rgb_encoder(batch["observation.images"])
        state_feat = self.state_proj(batch["observation.state"])
        return torch.cat([img_feat, state_feat], dim=-1)
```

## Learner Integration

Add `elif cfg.policy.type == "dsrl_ext":` branch in `learner.py`:

```python
if getattr(cfg.policy, "type", None) == "dsrl_ext":
    # DSRL branch — SAC in noise space
    for _utd_i in range(utd_ratio):
        batch = replay_buffer.sample(batch_size)
        
        # Critic update
        critic_loss = policy.compute_loss_critic(batch)
        optimizers["critic"].zero_grad()
        critic_loss.backward()
        clip_grad_norm_(policy.critic.parameters(), grad_clip)
        optimizers["critic"].step()
    
    # Actor update (after warmup)
    if not in_warmup:
        actor_loss = policy.compute_loss_actor(batch)
        optimizers["actor"].zero_grad()
        actor_loss.backward()
        clip_grad_norm_(policy.noise_actor.parameters(), grad_clip)
        optimizers["actor"].step()
        
        # Temperature update
        temp_loss = policy.compute_loss_temperature(batch)
        optimizers["temperature"].zero_grad()
        temp_loss.backward()
        optimizers["temperature"].step()
    
    # Target network EMA
    policy.update_target_networks()
```

## Actor Integration

In `actor.py`, the DSRL actor:
1. Gets obs from env
2. Encodes obs → obs_enc
3. Samples noise w ~ π^W(obs_enc)
4. Runs frozen π_dp(obs, noise=w_repeated) → actions
5. Executes actions in env
6. Stores (obs, noise_w, reward, next_obs, done) in replay buffer
7. Sends transition to learner via gRPC

Key difference from SAC/QC: replay buffer stores **noise w** (not robot actions).
Critic trains on Q(s, w), not Q(s, a).

## Replay Buffer Schema

| Field | Shape | Note |
|-------|-------|------|
| observation.state | (7,) | joint state |
| observation.images.front | (3,128,128) | front cam |
| observation.images.wrist | (3,128,128) | wrist cam |
| noise | (noise_dim,) | noise w used by actor |
| reward | (1,) | binary: -1 or 0 |
| done | (1,) | terminal flag |
| next_observation.state | (7,) | |
| next_observation.images.front | (3,128,128) | |
| next_observation.images.wrist | (3,128,128) | |

## Reward Design

Binary sparse, matching paper:
- Every step: reward = -1
- Success terminal: reward = 0, done = True
- Failure timeout: reward = -1, done = True (with mask=0 for bootstrap)

Success detected by: manual button (triangle on gamepad) or SARM binary mode.

## Key Differences from QC-FQL

| Aspect | QC-FQL | DSRL |
|--------|--------|------|
| Modifies π_dp weights | Yes (flow actor + one-step actor) | No (frozen) |
| Q-gradient target | Through flow/one-step actor weights | Through small noise MLP only |
| Reward sensitivity | Needs large Q-values (delta reward too small) | Binary -1/0 → clean Q-signal |
| BC anchoring | α_bc=100 bc_flow + distill | None needed (π_dp frozen) |
| Collapse risk | High (drift accumulation in large policy) | Low (small MLP, no policy weight change) |
| Architecture coupling | Tight (flow matching + critic + encoder) | Loose (π_dp is black box) |
