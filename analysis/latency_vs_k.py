"""Inference latency vs DDIM steps K for a LoopWatt diffusion checkpoint (proves DDIM is stepping).

Times one full inference (image encoder once + K denoising steps) at batch 1, with a device sync, on
a real observation from the dataset. Latency should be roughly encoder + K x (one U-Net step).

  python analysis/latency_vs_k.py --policy loopwatt/loopwatt_peg_diffusion_h64 --device mps
  # on the Jetson (lw310 env): --device cuda   (one GPU job at a time: wrap in flock /tmp/lw_gpu.lock)
"""
import argparse
import csv
import platform
import time
from pathlib import Path

import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.constants import OBS_IMAGES, OBS_STATE

p = argparse.ArgumentParser()
p.add_argument("--policy", default="loopwatt/loopwatt_peg_diffusion_h64")
p.add_argument("--dataset", default="loopwatt/loopwatt_peg_clean")
p.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 100])
p.add_argument("--reps", type=int, default=10)
p.add_argument("--warmup", type=int, default=3)
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda")
p.add_argument("--out", default="results/latency_vs_k.csv")
a = p.parse_args()
dev = torch.device(a.device)


def sync():
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


cfg = PreTrainedConfig.from_pretrained(a.policy)
cfg.device = a.device
policy = DiffusionPolicy.from_pretrained(a.policy, config=cfg).to(dev).eval()
pre, _ = make_pre_post_processors(cfg, pretrained_path=a.policy,
                                  preprocessor_overrides={"device_processor": {"device": a.device}})
meta = LeRobotDatasetMetadata(a.dataset)
ds = LeRobotDataset(a.dataset, episodes=[4], delta_timestamps=resolve_delta_timestamps(cfg, meta))
batch = pre({k: (v.unsqueeze(0) if torch.is_tensor(v) else [v]) for k, v in ds[100].items()})
cond_in = {OBS_STATE: batch[OBS_STATE],
           OBS_IMAGES: torch.stack([batch[k] for k in cfg.image_features], dim=-4)}
model = policy.diffusion
A = cfg.action_feature.shape[0]
print(f"scheduler={type(model.noise_scheduler).__name__} horizon={cfg.horizon} device={a.device}")

rows = []
with torch.no_grad():
    # encoder alone
    for _ in range(a.warmup):
        model._prepare_global_conditioning(cond_in)
    sync()
    enc = []
    for _ in range(a.reps):
        t0 = time.perf_counter(); gc = model._prepare_global_conditioning(cond_in); sync()
        enc.append((time.perf_counter() - t0) * 1e3)
    print(f"encoder: {np.median(enc):.1f} ms")
    for k in a.ks:
        model.num_inference_steps = k
        for _ in range(a.warmup):
            model.conditional_sample(1, global_cond=gc)
        sync()
        ts = []
        for _ in range(a.reps):
            t0 = time.perf_counter()
            g = model._prepare_global_conditioning(cond_in)
            model.conditional_sample(1, global_cond=g)
            sync()
            ts.append((time.perf_counter() - t0) * 1e3)
        model.noise_scheduler.set_timesteps(k)
        n_steps = len(model.noise_scheduler.timesteps)
        rows.append(dict(policy=a.policy, device=a.device, host=platform.node(), k=k, steps_run=n_steps,
                         lat_med_ms=round(float(np.median(ts)), 2), lat_p90_ms=round(float(np.percentile(ts, 90)), 2),
                         enc_med_ms=round(float(np.median(enc)), 2)))
        print(f"K={k:>3} ({n_steps} steps)  median {np.median(ts):7.1f} ms   p90 {np.percentile(ts, 90):7.1f} ms")

ks = np.array([r["k"] for r in rows], float); lat = np.array([r["lat_med_ms"] for r in rows])
slope, icpt = np.polyfit(ks, lat, 1)
r2 = 1 - ((lat - (slope * ks + icpt)) ** 2).sum() / ((lat - lat.mean()) ** 2).sum()
print(f"\nfit: latency = {icpt:.1f} ms + {slope:.2f} ms x K   (R^2 = {r2:.4f})")
out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"wrote {out}")
