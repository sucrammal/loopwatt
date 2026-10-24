"""Load a trained Diffusion Policy checkpoint so K is sweepable (P1.3 -> P1.5, P1.10, gate G4).

The P1 checkpoints were trained with DDPM over 100 timesteps:

  loopwatt/loopwatt_peg_diffusion   horizon 32, n_action_steps 16, n_obs_steps 2,
                                    resize_shape None, crop_shape (432, 576), 30k steps
  loopwatt/loopwatt_peg_act         chunk_size 32, n_action_steps 16, 50k steps

DDPM always runs all `num_train_timesteps` reverse steps, so K is not a knob with it. DDIM takes an
arbitrary number of evenly spaced steps over the same beta schedule, which is what lets us sweep
K in {4, 8, 16, 32}. The schedulers hold no learned parameters, so swapping DDPM for DDIM after
loading changes nothing about the weights. K above 100 is meaningless here: the trained chain is
only 100 steps long.
"""

from pathlib import Path

from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy, _make_noise_scheduler


def load_ddim_policy(policy_path: str | Path, k: int, device: str = "cuda") -> DiffusionPolicy:
    """A trained checkpoint with its scheduler replaced by DDIM at K steps."""
    policy = DiffusionPolicy.from_pretrained(str(policy_path))
    cfg = policy.config
    if k > cfg.num_train_timesteps:
        raise ValueError(f"K={k} exceeds the trained chain ({cfg.num_train_timesteps} timesteps)")
    cfg.noise_scheduler_type = "DDIM"
    cfg.num_inference_steps = k
    policy.diffusion.noise_scheduler = _make_noise_scheduler(
        "DDIM",
        num_train_timesteps=cfg.num_train_timesteps,
        beta_start=cfg.beta_start,
        beta_end=cfg.beta_end,
        beta_schedule=cfg.beta_schedule,
        clip_sample=cfg.clip_sample,
        clip_sample_range=cfg.clip_sample_range,
        prediction_type=cfg.prediction_type,
    )
    policy.diffusion.num_inference_steps = k
    return policy.to(device).eval()


def shape_args(policy: DiffusionPolicy, device: str = "cuda"):
    """An argparse-like namespace matching the checkpoint, for bench/chunk_bench.py's make_batch."""
    from argparse import Namespace

    cfg = policy.config
    shapes = list(cfg.image_features.values())
    _, h, w = shapes[0].shape
    return Namespace(
        device=device,
        cams=len(shapes),
        cam_hw=[h, w],
        resize=list(cfg.resize_shape) if cfg.resize_shape else None,
        crop_ratio=cfg.crop_ratio,
        crop_shape=list(cfg.crop_shape) if cfg.crop_shape else None,
        horizon=cfg.horizon,
    )
