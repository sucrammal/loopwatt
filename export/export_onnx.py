"""Export the Diffusion Policy to two ONNX graphs for TensorRT. Run on the Jetson (lw310 env).

  encoder.onnx: LeRobot's _prepare_global_conditioning with the resize/crop step removed (that step stays in
                PyTorch, runtime/trt_dp.py). Inputs: images (1, n_obs, n_cams, 3, h, w) already resized+cropped,
                state (1, n_obs, 6). Output: global_cond.
  unet.onnx:    LeRobot's DiffusionConditionalUnet1d. Inputs: sample (1, horizon, 6), timestep (1,) float32,
                global_cond. Output: noise_pred. The timestep is float so TensorRT never sees int64; the
                sinusoidal embedding gives the same values for float and int timesteps.

Writes to <out>/: encoder.onnx, unet.onnx, weights.pt (the exact policy weights, for the equivalence check),
meta.json (shapes + provenance). Then run export/build_engines.sh <out>.

Without --policy-path the weights are random (seeded), which is enough for the latency grid: latency
depends on the architecture and input shapes, not on the trained values. Pass --policy-path to export
engines for a trial, where the weights obviously do matter.

Example (the deployed shape):
  python export/export_onnx.py --horizon 32 --resize 0 0 --crop-shape 432 576 \
    --policy-path $HOME/ckpt/loopwatt_peg_diffusion_k8 --out export/engines/dp_peg_h32
"""

import argparse
import copy
import inspect
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT))

from chunk_bench import build_policy, make_batch  # noqa: E402
from lerobot.utils.constants import OBS_IMAGES, OBS_STATE  # noqa: E402
from runtime.trt_dp import resize_and_crop, rgb_encoders, shape_key  # noqa: E402

OPSET = 17  # opset 17: Mish and GroupNorm export as basic ops that TensorRT 8.6's parser handles
# torch >= 2.9 defaults to the dynamo exporter, which needs onnxscript and emits a different graph. Keep the
# TorchScript exporter that the AGX's torch 2.4 uses, so both boards build engines from the same kind of graph.
EXPORT_KW = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}


class EncoderGraph(nn.Module):
    """_prepare_global_conditioning on images that were already resized and center-cropped."""

    def __init__(self, model: nn.Module, n_cams: int):
        super().__init__()
        self.model = copy.deepcopy(model)
        for enc in rgb_encoders(self.model, n_cams):
            enc.resize = None
            enc.do_crop = False

    def forward(self, images, state):
        return self.model._prepare_global_conditioning({OBS_STATE: state, OBS_IMAGES: images})


class UNetGraph(nn.Module):
    def __init__(self, unet: nn.Module):
        super().__init__()
        self.unet = unet

    def forward(self, sample, timestep, global_cond):
        return self.unet(sample, timestep, global_cond=global_cond)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cams", type=int, default=2)
    p.add_argument("--cam-hw", type=int, nargs=2, default=[480, 640])
    p.add_argument("--resize", type=int, nargs=2, default=[240, 320], help="pass 0 0 for none")
    p.add_argument("--crop-ratio", type=float, default=0.9)
    p.add_argument("--crop-shape", type=int, nargs=2,
                   help="explicit crop (H W); crop_ratio only applies when --resize is set")
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--policy-path", help="trained checkpoint (HF repo id or local dir), e.g. "
                   "loopwatt/loopwatt_peg_diffusion. Its config overrides every shape flag above. "
                   "Needed for gate G4; without it the engines carry seeded random weights.")
    args = p.parse_args()
    args.device = "cuda"
    if args.resize == [0, 0]:
        args.resize = None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    if args.policy_path:
        from runtime.load_policy import load_ddim_policy, shape_args  # noqa: E402

        policy = load_ddim_policy(args.policy_path, k=16, device="cuda")  # K isn't part of either graph
        args = argparse.Namespace(**{**vars(args), **vars(shape_args(policy))})
    else:
        policy = build_policy(args, k=16)  # K isn't part of either graph
    model = policy.diffusion
    batch = make_batch(args)
    images = torch.stack([batch[k] for k in policy.config.image_features], dim=-4)
    images = resize_and_crop(model, images)
    state = batch[OBS_STATE]

    enc = EncoderGraph(model, args.cams).eval()
    cond = enc(images, state)
    ref = model._prepare_global_conditioning({OBS_STATE: state, OBS_IMAGES: torch.stack(
        [batch[k] for k in policy.config.image_features], dim=-4)})
    assert torch.allclose(cond, ref, atol=1e-5), "moving resize/crop out of the graph changed the encoder output"
    torch.onnx.export(enc, (images, state), out / "encoder.onnx", input_names=["images", "state"],
                      output_names=["global_cond"], opset_version=OPSET, **EXPORT_KW)

    sample = torch.randn(1, args.horizon, policy.config.action_feature.shape[0], device="cuda")
    timestep = torch.full((1,), 50.0, device="cuda")
    unet = UNetGraph(model.unet).eval()
    assert torch.allclose(unet(sample, timestep, cond), model.unet(sample, timestep.long(), global_cond=cond),
                          atol=1e-5), "float timestep changed the U-Net output"
    torch.onnx.export(unet, (sample, timestep, cond), out / "unet.onnx",
                      input_names=["sample", "timestep", "global_cond"], output_names=["noise_pred"],
                      opset_version=OPSET, **EXPORT_KW)

    torch.save(policy.state_dict(), out / "weights.pt")
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    meta = {
        "shapes": shape_key(policy.config),
        "weights": args.policy_path or f"random, torch.manual_seed({args.seed})",
        "config": {"cams": args.cams, "cam_hw": args.cam_hw, "resize": args.resize, "crop_ratio": args.crop_ratio,
                   "crop_shape": args.crop_shape, "horizon": args.horizon},
        "opset": OPSET,
        "torch": torch.__version__,
        "loopwatt_commit": commit,
        "exported_at": datetime.now().isoformat(timespec="seconds"),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    sizes = {f.name: f"{f.stat().st_size / 1e6:.0f} MB" for f in out.iterdir() if f.suffix in (".onnx", ".pt")}
    print(f"exported to {out}: {sizes}")


if __name__ == "__main__":
    main()
