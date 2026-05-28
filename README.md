# lerobot_dsrl

DSRL (Diffusion Steering via Latent-Space RL) — LeRobot plugin that runs
SAC in the **initial-noise space** of a frozen Diffusion Policy. A noise
actor picks the denoising seed; the frozen DP maps it to actions, so the
base policy is improved online without finetuning its weights.
Paper: [arXiv:2506.15799](https://arxiv.org/abs/2506.15799).

**Policy type key:** `dsrl_ext` (registered via `@PreTrainedConfig.register_subclass`).

## Install

```bash
uv pip install -e .          # into the same env as lerobot
```

## Run (HIL-SERL actor + learner)

Set `diffusion_pretrained_path` in the config to a trained DP checkpoint.

```bash
cfg=src/lerobot/rl/sim_dsrl_v5_hilserl_a6000_train.json
python -m lerobot.rl.learner --config_path $cfg   # GPU host
python -m lerobot.rl.actor   --config_path $cfg   # sim + gamepad host
```

Eval: `python -m lerobot.rl.eval_dsrl --mode dsrl --dsrl_ckpt <ckpt> --n_episodes 10`.
