"""TensorRT vs PyTorch equivalence check (gate G4). Run on the Jetson after build_engines.sh.

Same weights (weights.pt from the export), same observation and same starting noise into both engines.
Pass rule from the guide: the TensorRT-vs-PyTorch action difference must be much smaller than the
difference between K = 16 and K = 4 actions in PyTorch (here: at most 10% of it). Also prints the error
at each stage (encoder output, one U-Net step) so a failure points at the graph that caused it.

Example: python export/check_equivalence.py export/engines/dp_h64_r240x320 --precision fp16
"""

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT))

from chunk_bench import build_policy, make_batch  # noqa: E402
from lerobot.utils.constants import OBS_IMAGES, OBS_STATE  # noqa: E402
from runtime.trt_dp import TRTDiffusionPolicy  # noqa: E402


def max_abs(a, b) -> float:
    return (a.float() - b.float()).abs().max().item()


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("engine_dir")
    p.add_argument("--precision", default="fp16")
    p.add_argument("--seed", type=int, default=1, help="seed for the observation and the starting noise")
    p.add_argument("--ratio", type=float, default=0.1, help="pass if TRT error <= ratio x |K16 - K4|")
    args = p.parse_args()
    d = Path(args.engine_dir)
    cfg = json.loads((d / "meta.json").read_text())["config"]
    shape_args = argparse.Namespace(device="cuda", cams=cfg["cams"], cam_hw=cfg["cam_hw"], resize=cfg["resize"],
                                    crop_ratio=cfg["crop_ratio"], crop_shape=cfg.get("crop_shape"),
                                    horizon=cfg["horizon"])

    policy = build_policy(shape_args, k=16)
    policy.load_state_dict(torch.load(d / "weights.pt", map_location="cuda"))
    policy.eval()
    trt_policy = TRTDiffusionPolicy(policy, d, args.precision)
    model = policy.diffusion

    torch.manual_seed(args.seed)
    batch = make_batch(shape_args)
    noise = torch.randn(1, cfg["horizon"], policy.config.action_feature.shape[0], device="cuda")

    # Stage 1: encoder
    images = torch.stack([batch[k] for k in policy.config.image_features], dim=-4)
    cond_pt = model._prepare_global_conditioning({OBS_STATE: batch[OBS_STATE], OBS_IMAGES: images})
    cond_trt = trt_policy.global_cond(batch).clone()
    # Stage 2: one U-Net step on identical inputs
    t = torch.full((1,), 50, device="cuda")
    eps_pt = model.unet(noise, t, global_cond=cond_pt)
    eps_trt = trt_policy.unet(sample=noise, timestep=t.float(), global_cond=cond_pt)["noise_pred"].clone()

    # Stage 3: full inference
    def actions(runner, k):
        model.num_inference_steps = k
        return runner.predict_action_chunk(batch, noise=noise.clone()).clone()

    pt16, pt4, trt16 = actions(policy, 16), actions(policy, 4), actions(trt_policy, 16)
    model.num_inference_steps = 16

    err, ref = max_abs(trt16, pt16), max_abs(pt16, pt4)
    print(f"engines: {d} ({args.precision})")
    print(f"encoder   global_cond  max|TRT - PT| = {max_abs(cond_trt, cond_pt):.3e}   (|PT| max {cond_pt.abs().max():.3e})")
    print(f"U-Net     1 step       max|TRT - PT| = {max_abs(eps_trt, eps_pt):.3e}   (|PT| max {eps_pt.abs().max():.3e})")
    print(f"actions   K=16         max|TRT - PT| = {err:.3e}")
    print(f"reference K=16 vs K=4  max|PT16 - PT4| = {ref:.3e}")
    ok = err <= args.ratio * ref
    print(f"{'PASS' if ok else 'FAIL'}: TRT error is {err / ref:.1%} of the K16-vs-K4 difference "
          f"(limit {args.ratio:.0%})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
