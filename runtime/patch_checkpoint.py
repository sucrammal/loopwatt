"""Make a trained checkpoint runnable on the arm: swap DDPM for DDIM at a chosen K.

Why this exists. `loopwatt/loopwatt_peg_diffusion` was published with
`noise_scheduler_type: "DDPM"` and `num_inference_steps: null`. LeRobot then sets
K = num_train_timesteps = 100 (modeling_diffusion.py:244), so a plain `from_pretrained` gives ~4.1 s
per inference on the AGX -- about 8x the 533 ms chunk at T_a=16. DDPM also cannot be strided down
cleanly, because its reverse posterior variance is derived for consecutive timesteps.

DDIM is the sampler designed for strided sampling over the same beta schedule, and it holds no
learned parameters, so this is a config edit, not a different model. Nothing is retrained.

This writes a local copy of the checkpoint with config.json corrected, so `--policy.path` points at
an ordinary directory and no code has to monkey-patch the scheduler at load time. ACT has no
scheduler, so it is copied unchanged.

K is capped at num_train_timesteps (100 here).

Usage:
  python runtime/patch_checkpoint.py loopwatt/loopwatt_peg_diffusion --k 8   -> ~/ckpt/loopwatt_peg_diffusion_k8
  python runtime/patch_checkpoint.py loopwatt/loopwatt_peg_act              -> ~/ckpt/loopwatt_peg_act
"""
import argparse
import json
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    p = argparse.ArgumentParser()
    p.add_argument("repo_id")
    p.add_argument("--k", type=int, help="DDIM steps; omit for ACT or to leave the scheduler alone")
    p.add_argument("--out", help="default ~/ckpt/<name>[_k<K>]")
    p.add_argument("--revision", default="main")
    args = p.parse_args()

    src = Path(snapshot_download(args.repo_id, revision=args.revision))
    name = args.repo_id.split("/")[-1] + (f"_k{args.k}" if args.k else "")
    out = Path(args.out).expanduser() if args.out else Path.home() / "ckpt" / name
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(src, out, symlinks=False)

    cfg_path = out / "config.json"
    cfg = json.loads(cfg_path.read_text())
    before = (cfg.get("noise_scheduler_type"), cfg.get("num_inference_steps"))
    if args.k is not None:
        if cfg.get("type") != "diffusion":
            p.error(f"--k only applies to a diffusion policy, this is '{cfg.get('type')}'")
        chain = cfg.get("num_train_timesteps", 100)
        if args.k > chain:
            p.error(f"K={args.k} exceeds the trained chain ({chain} timesteps)")
        cfg["noise_scheduler_type"] = "DDIM"
        cfg["num_inference_steps"] = args.k
        cfg_path.write_text(json.dumps(cfg, indent=4))

    print(f"{args.repo_id} -> {out}")
    print(f"  type               {cfg.get('type')}")
    print(f"  scheduler          {before[0]}/{before[1]} -> "
          f"{cfg.get('noise_scheduler_type')}/{cfg.get('num_inference_steps')}")
    for key in ("horizon", "chunk_size", "n_action_steps", "n_obs_steps", "crop_shape", "resize_shape"):
        if key in cfg:
            print(f"  {key:<18} {cfg[key]}")
    print(f"\nuse it with:  --policy.path={out}")


if __name__ == "__main__":
    main()
