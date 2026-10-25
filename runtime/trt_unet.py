"""Run only the Diffusion Policy U-Net on TensorRT, inside an otherwise untouched LeRobot policy.

Why only the U-Net. Per inference the encoder runs once (~18 ms on the AGX at crop 432x576) and the
U-Net runs K times (~41 ms each in PyTorch). So the U-Net is the only part that scales with K, and
swapping it alone captures nearly all of the speedup:

    PyTorch  L = 21 + 41*K ms      ->  K=16: 677 ms   (infeasible: needs T_a >= 21 and <= 10)
    hybrid   L = 21 + k_trt*K ms   ->  K=16: ~150 ms  (feasible, and d drops from 21 to 5)

Why it is a drop-in. DiffusionModel.conditional_sample calls
`self.unet(sample, timestep, global_cond=global_cond)` and nothing else, so replacing that one
attribute leaves every surrounding behaviour as LeRobot wrote it: select_action's observation and
action queues, the processor pipelines, the DDIM scheduler, the n_action_steps slice. Compare with
runtime/trt_dp.py, which replaces the whole inference path and therefore has no select_action and
cannot be driven by lerobot-rollout.

Engines come from export/export_onnx.py --policy-path + export/build_engines.sh. Only unet_*.plan is
used here; the encoder engine is ignored. Changing K needs no rebuild, because the denoising loop
stays in LeRobot.

Self-check against PyTorch on the same weights, observation and starting noise:
  python runtime/trt_unet.py ~/ckpt/loopwatt_peg_diffusion_k8 export/engines/dp_peg_h32 --precision fp16
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

from runtime.trt_dp import TRTEngine, shape_key  # noqa: E402


class TRTUNet(nn.Module):
    """Drop-in for DiffusionConditionalUnet1d: one engine call per denoising step.

    Holds no parameters, so .to()/.eval()/.float() on the policy are no-ops for it. The engine's
    output buffer is reused across calls, so the result is cloned before it is handed back.
    """

    def __init__(self, engine_path: str | Path):
        super().__init__()
        self.engine = TRTEngine(Path(engine_path))

    def forward(self, sample: Tensor, timestep: Tensor, global_cond: Tensor | None = None) -> Tensor:
        # LeRobot passes an int64 timestep; the ONNX graph takes it as float32 so TensorRT never sees
        # int64. The sinusoidal embedding gives the same values either way.
        out = self.engine(sample=sample, timestep=timestep.to(torch.float32), global_cond=global_cond)
        return out["noise_pred"].clone().to(sample.dtype)


def attach_trt_unet(policy, engine_dir: str | Path, precision: str = "fp16"):
    """Replace policy.diffusion.unet with the TensorRT engine built for this policy's shapes."""
    engine_dir = Path(engine_dir)
    built_for = json.loads((engine_dir / "meta.json").read_text())["shapes"]
    have = shape_key(policy.config)
    if built_for != have:
        raise ValueError(
            f"engine shapes do not match this policy.\n  engine: {built_for}\n  policy: {have}\n"
            f"Re-export with: python export/export_onnx.py --policy-path <ckpt> --out {engine_dir}"
        )
    policy.diffusion.unet = TRTUNet(engine_dir / f"unet_{precision}.plan")
    return policy


@torch.no_grad()
def _self_check():
    """Same weights, same observation, same starting noise, PyTorch U-Net vs TensorRT U-Net.

    Pass rule (docs/P1_guide.md, gate G4): the TRT-vs-PyTorch action difference must be far smaller
    than the K=16-vs-K=4 difference in PyTorch. Anything near that reference means the engine is
    changing the actions as much as halving the compute budget would.
    """
    p = argparse.ArgumentParser()
    p.add_argument("policy_path", help="a checkpoint dir, e.g. ~/ckpt/loopwatt_peg_diffusion_k8")
    p.add_argument("engine_dir")
    p.add_argument("--precision", default="fp16")
    p.add_argument("--ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    from chunk_bench import make_batch  # noqa: E402
    from runtime.load_policy import load_ddim_policy, shape_args  # noqa: E402

    policy = load_ddim_policy(Path(args.policy_path).expanduser(), k=16, device="cuda")
    sargs = shape_args(policy)
    torch.manual_seed(args.seed)
    batch = make_batch(sargs)
    noise = torch.randn(1, policy.config.horizon, policy.config.action_feature.shape[0], device="cuda")

    def actions(k):
        policy.diffusion.num_inference_steps = k
        return policy.predict_action_chunk(dict(batch), noise=noise.clone()).clone()

    pt16, pt4 = actions(16), actions(4)
    attach_trt_unet(policy, args.engine_dir, args.precision)
    trt16 = actions(16)

    err = (trt16.float() - pt16.float()).abs().max().item()
    ref = (pt16.float() - pt4.float()).abs().max().item()
    print(f"policy  {args.policy_path}")
    print(f"engine  {args.engine_dir} ({args.precision})")
    print(f"actions K=16   max|TRT - PT|    = {err:.3e}")
    print(f"ref     K16/K4 max|PT16 - PT4|  = {ref:.3e}")
    ok = err <= args.ratio * ref
    print(f"{'PASS' if ok else 'FAIL'}: TRT error is {err / ref:.1%} of the K16-vs-K4 difference "
          f"(limit {args.ratio:.0%})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    _self_check()
