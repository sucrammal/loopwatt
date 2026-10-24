"""Does the trained checkpoint actually load and run on the AGX? Offline, no robot, no cameras.

Checks the whole inference path the trials will use: weights, the preprocessor/postprocessor
pipelines from the checkpoint (so normalization is the trained one, not defaults), CUDA, and the
chunking behaviour of select_action -- one inference, then n_action_steps-1 cheap queue pops.

Usage: python runtime/smoke_policy.py ~/ckpt/loopwatt_peg_diffusion_k8 [--ticks 34]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from lerobot.common.control_utils import predict_action
from lerobot.policies.factory import make_pre_post_processors, get_policy_class
from lerobot.configs.policies import PreTrainedConfig

TASK = "Pick up the peg and insert it into the hole"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("policy_path")
    p.add_argument("--ticks", type=int, default=34, help="enough to cross a chunk boundary twice")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    cfg = PreTrainedConfig.from_pretrained(args.policy_path)
    cfg.device = args.device
    policy = get_policy_class(cfg.type).from_pretrained(args.policy_path, config=cfg)
    policy.eval()
    # The pipelines were saved with device_processor.device = "cuda" (it trained on a CUDA box), so
    # loading them anywhere else fails until that step is overridden.
    dev_override = {"device_processor": {"device": args.device}}
    pre, post = make_pre_post_processors(cfg, pretrained_path=args.policy_path,
                                        preprocessor_overrides=dev_override,
                                        postprocessor_overrides=dev_override)
    raw = json.loads((Path(args.policy_path) / "config.json").read_text())

    n_act = raw["n_action_steps"]
    print(f"loaded {raw['type']}  scheduler={raw.get('noise_scheduler_type')} "
          f"K={raw.get('num_inference_steps')}  horizon={raw.get('horizon', raw.get('chunk_size'))} "
          f"n_action_steps={n_act}")
    print(f"params: {sum(x.numel() for x in policy.parameters()) / 1e6:.1f} M on {args.device}")

    cams = [k.split(".")[-1] for k in cfg.input_features if "image" in k]
    h, w = next(iter(cfg.image_features.values())).shape[1:]
    print(f"cameras: {cams} at {h}x{w}\n")

    def observation():
        obs = {"observation.state": np.zeros(6, dtype=np.float32)}
        for c in cams:
            obs[f"observation.images.{c}"] = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
        return obs

    device = torch.device(args.device)
    for _ in range(3):   # warm up CUDA kernels and fill the queue once
        predict_action(observation(), policy, device, pre, post, use_amp=False,
                       task=TASK, robot_type="so100_follower")
    policy.reset()

    lats, acts = [], []
    for i in range(args.ticks):
        t0 = time.perf_counter()
        a = predict_action(observation(), policy, device, pre, post, use_amp=False,
                           task=TASK, robot_type="so100_follower")
        torch.cuda.synchronize() if args.device == "cuda" else None
        lats.append((time.perf_counter() - t0) * 1e3)
        acts.append(a.detach().float().cpu().numpy().ravel())

    slow = [i for i, t in enumerate(lats) if t > 5 * min(lats)]
    print("tick latencies (ms), * = a real inference:")
    for i in range(0, args.ticks, 17):
        row = "  ".join(f"{lats[j]:6.1f}{'*' if j in slow else ' '}" for j in range(i, min(i + 17, args.ticks)))
        print(f"  {i:>3}: {row}")
    print(f"\ninference ticks at {slow} -> every {slow[1] - slow[0] if len(slow) > 1 else '?'} ticks "
          f"(n_action_steps={n_act})")
    print(f"L = {max(lats[j] for j in slow):.1f} ms worst, {min(lats[j] for j in slow):.1f} ms best")
    print(f"queue-pop ticks: {np.median([t for i, t in enumerate(lats) if i not in slow]):.2f} ms median")

    a = np.stack(acts)
    print(f"\naction range per joint (should look like degrees, not ~0 or ~1e3):")
    print("  min " + " ".join(f"{x:8.2f}" for x in a.min(0)))
    print("  max " + " ".join(f"{x:8.2f}" for x in a.max(0)))
    if np.abs(a).max() < 1e-3:
        print("\nWARNING: actions are ~0 -- normalization or the processor pipeline is wrong")


if __name__ == "__main__":
    main()
