# DSRL: Steering Diffusion Policy with Latent Space RL

**Paper**: Wagenmaker, Nakamoto, Zhang, Park, Yagoub, Nagabandi, Gupta, Levine (UC Berkeley / UW / Amazon), Jun 2025
**Code**: github.com/nakamotoo/dsrl_pi0
**arxiv**: 2506.15799

## Core Idea

RL in noise space, NOT action/weight space. π_dp stays **FROZEN**.

```
Standard:  w ~ N(0,I) → denoise via π_dp → action a
DSRL:      w ~ π^W(s) → denoise via π_dp(s,w) → action a
```

Learn small MLP π^W(s) → w that picks good noise → π_dp maps to good action.
Reframes problem as latent-action MDP M^W = (S, W, P^W, p_0, r^W, γ).

Key advantage: agnostic to policy architecture. Works on 3.3B pi_0 with 8GB GPU.

## DSRL-NA (Noise Aliased) — Main Algorithm

**Insight**: diffusion denoising contracts — many w map to same a. So offline (s,a) data covers noise vectors never explicitly sampled.

### Three Networks

| Network | Input | Output | Purpose |
|---------|-------|--------|---------|
| Q^A | (s, a) | scalar | Action-space critic, trained on original offline data |
| Q^W | (s, w) | scalar | Noise-space critic, distilled from Q^A |
| π^W | s | (μ_w, σ_w) | Noise policy, maximizes Q^W |

### Training Loop

```
1. Update Q^A (standard Bellman on action space):
   L(Q^A) = E_{(s,a,r,s')~B, a'~π_dp(s',π^W(s'))} [ (Q^A(s,a) - r - γ*Q_target^A(s',a'))² ]

2. Update Q^W (distill Q^A → noise space):
   L(Q^W) = E_{s~B, w~N(0,I)} [ (Q^W(s,w) - Q^A(s, π_dp(s,w)))² ]
   → sample random w, run π_dp forward, match Q^W to Q^A

3. Update π^W (maximize Q^W):
   L(π^W) = -E_{s~B} [ Q^W(s, π^W(s)) ]
```

### DSRL-SAC Variant (Simpler)
Single critic Q^W, single actor π^W. No Q^A. Direct SAC in noise space.
Used for pi_0 (where offline action-space data not available in same format).

## Key Design Choices

| Choice | Value | Why |
|--------|-------|-----|
| Noise bounds | b_W ∈ [0.5, 3] | Prevents OOD noise queries |
| UTD | ≥20 | Sample efficiency |
| n-step returns | n=3 (resfit), varies (DSRL) | Sparse reward propagation |
| Symmetric sampling | 50/50 offline/online | Data mixing |
| Layer norm | all but final layer | Stabilize Q |
| Target smoothing | Polyak τ=0.005 | Standard SAC |
| REDQ ensemble | 2 (online), 10 (offline/pi0) | Overestimation control |

## Reward Structure

**All tasks use binary sparse reward (0/1 success).** No shaping. No delta. No dense.

This is critical vs our QC-FQL experience: QC collapsed with delta SARM (SNR too low).
DSRL sidesteps this — Q^W/Q^A see full-scale binary reward → clean gradient.

## pi_0 Specific Tricks

1. **Single-step noise trick**: pi_0 chunk=50, action_dim=32 → W=R^1600 too high.
   Solution: learn π^W_single(s) ∈ R^32, repeat across all 50 chunk positions.
   Works because noise space is well-structured.

2. **Feature extraction**: state + last VLM hidden token (2048-dim) + shallow CNN on images.
   CNN: 4 conv layers, features (32,32,32,32).

3. **Remote inference**: pi_0 runs on policy server, DSRL trains on local RTX 3070 (8GB VRAM).

## Adaptation Plan for Our Setting

### What matches
- We have frozen diffusion policy (will train one)
- SERL-like actor-learner topology (learner = DL_A6000, actor = local)
- Binary reward available (manual buttons: triangle=success, circle=failure)
- ResNet18 vision encoder already in place

### What differs
- Our π_dp = lerobot DiffusionPolicy (DDIM, not flow matching like pi_0)
  → DDIM with σ_t=0 is deterministic given w → same noise-aliasing property holds
- Smaller model (~78M vs 3.3B) → can run locally, no need for remote inference server
- We have SARM reward model (can use binary mode)
- 6-stage assembly task → sparse reward natural (success at end)
- Our chunk = 16, action_dim = 5 → W = R^(5*16) = R^80 → manageable, no single-step trick needed

### Architecture Mapping

| DSRL component | Our implementation |
|----------------|-------------------|
| π_dp (frozen) | lerobot DiffusionPolicy (DDIM, pretrained) |
| Q^A critic | MLP, input=(s_enc, a), 4 layers, 512 hidden, LayerNorm |
| Q^W critic | MLP, input=(s_enc, w), 4 layers, 512 hidden, LayerNorm |
| π^W actor | MLP, input=s_enc, output=(μ_w, log_σ_w) ∈ R^80, 3 layers, 512 hidden |
| s_enc | Shared ResNet18 encoder (frozen, from π_dp) + state proj |

### Hyperparameters (initial)

| Param | Value | Source |
|-------|-------|--------|
| LR actor | 1e-4 | Table 11 (pi_0) |
| LR critic | 3e-4 | Table 11 |
| γ | 0.97 | Table 10 (WidowX real) — matches our short episodes |
| τ | 0.005 | Universal |
| b_W | 2.0 | Table 10 |
| batch_size | 256 | Universal |
| UTD | 20 | Recommended minimum |
| num_critics | 2 | Online setting |
| grad_steps/update | 20 | Table 11 |
| target_entropy | 0 | Table 11 (real-world) |
| critic_warmup | 4000 | Our experience from QC |
| denoising steps train | 100 | Match pretrain |
| denoising steps infer | 10 | Match pretrain |

## Comparison with Our Prior Approaches

| Approach | Modifies π | Residual | Noise-space | Reward | Result |
|----------|-----------|----------|-------------|--------|--------|
| HIL-SERL SAC | yes (gaussian actor) | no | no | binary CNN | slow convergence |
| ResFiT residual | no (frozen base) | yes (per-step) | no | binary sparse | untested in our env |
| QC-FQL | yes (flow actor) | no | no | delta SARM | collapsed (SNR) |
| **DSRL** | **no (frozen diffusion)** | **no** | **yes** | **binary sparse** | **TBD** |

DSRL's key advantage: Q-gradient never backprops through π_dp. Only through small MLPs.
No weight modification → no catastrophic forgetting. No drift accumulation.

## Results from Paper (Key Numbers)

- Robomimic Can: 0.5 → 1.0 in 500K env steps
- WidowX pick-place: 20% → 100% in 5K steps (~100 eps)
- pi_0 Libero: 20% → 100% in 10K steps
- pi_0 real toaster: 5/20 → 18/20 in 80 eps

All with binary sparse reward. No shaping needed.

## Implementation Plan

Separate repo: `lerobot_dsrl/` (like `lerobot_policy_qc/`).

Key classes:
1. `DSRLConfig` — config dataclass
2. `DSRLPolicy` — wraps frozen π_dp + noise actor π^W + critics Q^A/Q^W
3. `NoiseActor` — MLP π^W(s) → (μ_w, σ_w), tanh squashing to [-b_W, b_W]
4. `ActionCritic` — Q^A(s, a), MLP ensemble
5. `NoiseCritic` — Q^W(s, w), MLP ensemble

Wire into lerobot `learner.py` / `actor.py` via same `compute_loss_critic` / `compute_loss_actor` interface.

## Code Implementation Details (from dsrl_pi0 repo)

### Repo structure (JAX/Flax)
```
dsrl_pi0/
  jaxrl2/agents/pixel_sac/pixel_sac_learner.py  # main agent
  jaxrl2/agents/pixel_sac/actor_updater.py       # actor loss
  jaxrl2/agents/pixel_sac/critic_updater.py      # critic loss
  jaxrl2/networks/mlp.py                          # MLP + LayerNorm
  jaxrl2/networks/learned_std_normal_policy.py    # TanhNormal actor
  jaxrl2/networks/values/state_action_ensemble.py # vmap'd Q ensemble
  jaxrl2/networks/encoders/networks.py            # small CNN encoder
  examples/train_sim.py                           # sim entry point
  examples/train_utils_sim.py                     # training loop
  openpi/                                         # forked pi0 (noise input mod)
```

### Critical: SAC outputs SINGLE noise vector (dim=32), repeated across chunk
- `action_dim = 32` (pi0 latent dim), NOT `chunk * 32`
- Actor: TanhNormal dist over R^32, squashed to [-b_W, b_W]
- At rollout: noise repeated to fill chunk positions → pad to pi0 horizon
- This means DSRL-SAC variant, not DSRL-NA

### No SERL / no actor-learner split in code
- Single-process synchronous training loop
- Real robot: WebSocket for pi0 inference (not gRPC)
- Training loop: collect 1 episode → UTD gradient steps → repeat

### Training loop pseudocode
```python
while grad_steps < max_steps:
    traj = collect_traj(agent, pi0, env)  # 1 full episode
    buffer.add(traj)                       # per-query-step transitions
    for _ in range(len(traj) * UTD):       # UTD=20 (sim), 30 (real)
        batch = buffer.sample(256)
        agent.update(batch)                # SAC: critic + actor + temp
```

### Reward: -1 per step, 0 at success terminal
```python
rewards = [-1, -1, ..., -1, 0]  # success
rewards = [-1, -1, ..., -1]     # failure (never terminates)
masks   = [ 1,  1, ...,  0]     # mask=0 at terminal
```
discount stored per transition = γ^query_freq (compressed multi-step).

### Actor loss (standard SAC reparam, NOT through diffusion)
```python
noise = actor.sample(obs)           # reparam trick
q = critic(obs, noise).min(dim=0)   # or mean
loss = (alpha * log_prob - q).mean()
```
Q-gradient flows through noise only. Zero backprop through pi0.

### No offline data in code
Pure online RL. No demo buffer. No BC regularization.
"Prior" = pi0 itself (random Gaussian noise through pi0 → reasonable motions).

## Critical Adaptations for Our Setting

### 1. We use DDIM not flow matching
DDIM with σ_t=0 is deterministic given initial noise → same aliasing property.
Need to modify DiffusionPolicy.generate_actions() to accept external noise w.

### 2. Our noise dim = action_dim (5), NOT latent dim
lerobot DiffusionPolicy denoises in action space (not latent).
U-Net input: (batch, horizon, action_dim) = (B, 16, 5).
Initial noise: w ∈ R^(16×5) = R^80.
Following paper's single-step trick: learn w ∈ R^5, repeat across horizon positions.

### 3. Need actor-learner split (our SERL topology)
Paper code is single-process. We need:
- Learner on DL_A6000 (GPU, SAC updates)
- Actor on local PC (env + gamepad + frozen π_dp inference)
- gRPC for param sync (same as QC/SAC in lerobot)

### 4. Encoder strategy
Paper uses separate small CNN (4-layer, 32 channels per layer).
We could: (a) train separate small CNN, (b) freeze ResNet18 from π_dp and project.
Option (b) saves compute + captures π_dp's visual understanding.

## Open Questions

1. **Single noise (R^5 repeat) vs full noise (R^80)**: paper uses R^32 repeat for pi0.
   Our action_dim=5, horizon=16 → R^5 repeat = 80-dim noise with structure.
   Start with repeat (simpler, matches paper).
2. **SARM vs manual reward**: manual buttons most faithful to paper (binary sparse).
   SARM binary mode as backup if manual is too slow.
3. **Encoder sharing**: try frozen ResNet18 from π_dp first. Fall back to separate CNN.
4. **DSRL-NA vs DSRL-SAC**: code uses SAC only. Start with SAC.
   Add NA (dual-critic) later if sample efficiency insufficient.
