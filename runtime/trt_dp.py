"""Diffusion Policy inference with TensorRT engines (P1.5). Drop-in for LeRobot's predict_action_chunk.

Two engines, built by export/export_onnx.py + export/build_engines.sh:
  encoder: resized+cropped images (B, n_obs, n_cams, 3, h, w) + state (B, n_obs, 6) -> global_cond
           (LeRobot's _prepare_global_conditioning minus the resize/crop step). Runs once per inference.
  unet:    noisy actions (B, horizon, 6) + timestep (B,) float + global_cond -> noise prediction.
           Runs K times per inference.

Everything else stays in PyTorch and is LeRobot's own code, so it matches the PyTorch engine exactly:
the resize/crop modules of the policy's encoders, the diffusers DDIM scheduler (set_timesteps / step),
and the n_action_steps slice at the end of DiffusionModel.generate_actions. Changing K needs no rebuild:
the denoising loop is here, not in the engine.
"""

import json
from pathlib import Path

import tensorrt as trt
import torch
from torch import Tensor, nn

from lerobot.utils.constants import OBS_STATE

TRT_TO_TORCH = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32}


class TRTEngine:
    """One serialized engine. Inputs and outputs are CUDA torch tensors used in place (no host copies).

    Runs on torch's current CUDA stream, so it is ordered with the surrounding torch ops. Output tensors
    are reused across calls: clone them if you need to keep a result past the next call.
    """

    def __init__(self, path: Path):
        logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(logger, "")  # GroupNorm exports as the InstanceNormalization_TRT plugin
        with open(path, "rb") as f:
            self.engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"could not load TensorRT engine {path}")
        self.context = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        is_input = {n: self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT for n in names}
        self.input_dtypes = {
            n: TRT_TO_TORCH[self.engine.get_tensor_dtype(n)] for n in names if is_input[n]
        }
        self.outputs = {
            n: torch.empty(
                tuple(self.engine.get_tensor_shape(n)),
                dtype=TRT_TO_TORCH[self.engine.get_tensor_dtype(n)],
                device="cuda",
            )
            for n in names
            if not is_input[n]
        }
        for n, t in self.outputs.items():
            self.context.set_tensor_address(n, t.data_ptr())

    def __call__(self, **inputs: Tensor) -> dict[str, Tensor]:
        keep = []  # inputs must stay alive until the engine is enqueued
        for name, dtype in self.input_dtypes.items():
            t = inputs[name].to(dtype).contiguous()
            keep.append(t)
            self.context.set_tensor_address(name, t.data_ptr())
        if not self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        return self.outputs


def rgb_encoders(model: nn.Module, n_cams: int) -> list[nn.Module]:
    """The policy's per-camera encoders (or the shared one, repeated)."""
    enc = model.rgb_encoder
    return list(enc) if isinstance(enc, nn.ModuleList) else [enc] * n_cams


def resize_and_crop(model: nn.Module, images: Tensor) -> Tensor:
    """(B, S, N, C, H, W) -> (B, S, N, C, h, w) with each camera encoder's own eval-mode resize + center crop."""
    out = []
    for i, enc in enumerate(rgb_encoders(model, images.shape[2])):
        x = images[:, :, i].flatten(0, 1)
        if enc.resize is not None:
            x = enc.resize(x)
        if enc.do_crop:
            x = enc.center_crop(x)
        out.append(x.unflatten(0, images.shape[:2]))
    return torch.stack(out, dim=2)


def shape_key(config) -> dict:
    """Everything that fixes the engines' input/output shapes. Engines only work for a matching policy."""
    return {
        "horizon": config.horizon,
        "n_obs_steps": config.n_obs_steps,
        "image_features": {k: list(v.shape) for k, v in config.image_features.items()},
        "state_dim": config.robot_state_feature.shape[0],
        "action_dim": config.action_feature.shape[0],
        "resize_shape": list(config.resize_shape) if config.resize_shape else None,
        "crop_shape": list(config.crop_shape) if config.crop_shape else None,
    }


class TRTDiffusionPolicy:
    """Wraps a LeRobot DiffusionPolicy (for its config, preprocessing and scheduler) around TRT engines.

    The policy's own encoder/U-Net weights are not used: the engines carry the weights they were built from.
    K is read from policy.diffusion.num_inference_steps at every call, like the PyTorch path.
    """

    def __init__(self, policy, engine_dir: str | Path, precision: str = "fp16"):
        engine_dir = Path(engine_dir)
        self.policy = policy
        self.model = policy.diffusion
        self.config = policy.config
        built_for = json.loads((engine_dir / "meta.json").read_text())["shapes"]
        if built_for != shape_key(self.config):
            raise ValueError(f"engines built for {built_for}, policy has {shape_key(self.config)}")
        self.encoder = TRTEngine(engine_dir / f"encoder_{precision}.plan")
        self.unet = TRTEngine(engine_dir / f"unet_{precision}.plan")
        self.precision = precision

    @torch.no_grad()
    def global_cond(self, batch: dict[str, Tensor]) -> Tensor:
        images = torch.stack([batch[k] for k in self.config.image_features], dim=-4)
        images = resize_and_crop(self.model, images)
        return self.encoder(images=images, state=batch[OBS_STATE])["global_cond"]

    @torch.no_grad()
    def sample(self, global_cond: Tensor, noise: Tensor | None = None) -> Tensor:
        """Same loop as DiffusionModel.conditional_sample, with the U-Net call going to TensorRT."""
        bsize = global_cond.shape[0]
        x = noise if noise is not None else torch.randn(
            bsize, self.config.horizon, self.config.action_feature.shape[0], device="cuda"
        )
        sched = self.model.noise_scheduler
        sched.set_timesteps(self.model.num_inference_steps)
        steps = sched.timesteps.to("cuda", torch.float32)
        for i, t in enumerate(sched.timesteps):
            eps = self.unet(sample=x, timestep=steps[i].expand(bsize), global_cond=global_cond)["noise_pred"]
            x = sched.step(eps, t, x).prev_sample
        return x

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], noise: Tensor | None = None) -> Tensor:
        """Matches DiffusionPolicy.predict_action_chunk on an offline batch (images (B, S, C, H, W) per camera)."""
        actions = self.sample(self.global_cond(batch), noise)
        start = self.config.n_obs_steps - 1
        return actions[:, start : start + self.config.n_action_steps]

