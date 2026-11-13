"""SmolVLA with the action expert's denoise step in TensorRT (hybrid, like runtime/trt_dp.py).

The VLM prefix pass (vision encoder + first 16 text layers) stays in PyTorch and runs once per chunk.
Its per-layer K/V cache is stacked into two tensors and handed to the engine, which runs one Euler
step of the action expert (embed_suffix -> 16 expert layers -> action_out_proj). LeRobot's own
euler_integrate drives the loop, so K changes need no rebuild.

Engine: export/export_smolvla_expert.py + trtexec (see that file). Shapes are fixed by the number of
cameras and the tokenizer length, so one engine per camera count.
"""
import json
import math
from pathlib import Path

import torch

import lerobot.policies.smolvla.modeling_smolvla as ms
import lerobot.policies.smolvla.smolvlm_with_expert as swe
from lerobot.policies.common.flow_matching import euler_integrate
from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks

from runtime.trt_dp import TRTEngine


# ---- export-friendly drop-ins (TensorRT has no float64, and slice-assignment exports poorly) ----
def sinusoidal_f32(time, dimension, min_period, max_period, device="cpu"):
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=torch.float32, device=time.device)
    period = min_period * (max_period / min_period) ** fraction
    sin_input = time[..., None].float() * (1.0 / period * 2 * math.pi)
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=-1)


def apply_rope_cat(x, positions, max_wavelength=10_000):
    d_half = x.shape[-1] // 2
    dtype = x.dtype
    x = x.to(torch.float32)
    freq_exponents = (2.0 / x.shape[-1]) * torch.arange(d_half, dtype=torch.float32, device=x.device)
    timescale = max_wavelength**freq_exponents
    radians = positions[..., None].to(torch.float32) / timescale[None, None, :]
    radians = radians[..., None, :]
    sin, cos = torch.sin(radians), torch.cos(radians)
    x1, x2 = x.split(d_half, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(dtype)


def patch_for_export():
    ms.create_sinusoidal_pos_embedding = sinusoidal_f32
    swe.apply_rope = apply_rope_cat


class _KV:
    def __init__(self, k, v):
        self.keys, self.values = k, v


class StaticKV:
    """Stands in for transformers' DynamicCache during one denoise step: same reads, no mutation."""

    def __init__(self, keys, values):  # sequences of [B, H, P, D]
        self.layers = [_KV(k, v) for k, v in zip(keys, values)]

    def update(self, k, v, layer_idx):
        L = self.layers[layer_idx]
        return torch.cat([L.keys, k], dim=2), torch.cat([L.values, v], dim=2)

    def crop(self, n):
        pass


class ExpertStep(torch.nn.Module):
    """(x_t, timestep, prefix_pad, prefix_k, prefix_v) -> v_t. prefix_k/v: [L, B, H, P, D]."""

    def __init__(self, flow_model):
        super().__init__()
        self.m = flow_model

    def forward(self, x_t, timestep, prefix_pad, prefix_k, prefix_v):
        """VLAFlowMatching.denoise_step, with the mask/position math in int32 (TensorRT has no bool CumSum)."""
        m = self.m
        kv = StaticKV(prefix_k.unbind(0), prefix_v.unbind(0))
        suffix_embs, suffix_pad, suffix_att = m.embed_suffix(x_t, timestep)
        B, S, P = x_t.shape[0], suffix_pad.shape[1], prefix_pad.shape[1]
        prefix_bool = prefix_pad > 0
        prefix_2d = prefix_bool[:, None, :].expand(B, S, P)
        csum = torch.cumsum(suffix_att.to(torch.int32), dim=1)                  # make_att_2d_masks
        suffix_2d = (csum[:, None, :] <= csum[:, :, None]) & (suffix_pad[:, None, :] & suffix_pad[:, :, None])
        full_2d = torch.cat([prefix_2d, suffix_2d], dim=2)
        offsets = torch.sum(prefix_pad.to(torch.int32), dim=-1)[:, None]
        position_ids = offsets + torch.cumsum(suffix_pad.to(torch.int32), dim=1) - 1
        outs, _ = m.vlm_with_expert.forward(attention_mask=full_2d, position_ids=position_ids,
                                           past_key_values=kv, inputs_embeds=[None, suffix_embs],
                                           use_cache=m.config.use_cache)
        out = outs[1][:, -m.config.chunk_size:].to(torch.float32)
        return m.action_out_proj(out)


def prefix_cache(model, images, img_masks, lang_tokens, lang_masks, state):
    """Run the VLM prefix once (PyTorch). Returns pad mask [B,P] and stacked K, V [L,B,H,P,D]."""
    embs, pad, att = model.embed_prefix(images, img_masks, lang_tokens, lang_masks, state=state)
    att2d = make_att_2d_masks(pad, att)
    pos = torch.cumsum(pad, dim=1) - 1
    _, cache = model.vlm_with_expert.forward(attention_mask=att2d, position_ids=pos, past_key_values=None,
                                             inputs_embeds=[embs, None], use_cache=True)
    k = torch.stack([layer.keys for layer in cache.layers])
    v = torch.stack([layer.values for layer in cache.layers])
    return pad, k, v


class TRTSmolVLA:
    """Hybrid SmolVLA: PyTorch prefix + TensorRT expert step. Mirrors VLAFlowMatching.sample_actions."""

    def __init__(self, policy, engine_dir, precision="fp16"):
        self.policy, self.model, self.cfg = policy, policy.model, policy.config
        d = Path(engine_dir)
        self.meta = json.loads((d / "meta.json").read_text())
        self.engine = TRTEngine(d / f"expert_{precision}.plan")

    @torch.no_grad()
    def sample_actions(self, images, img_masks, lang_tokens, lang_masks, state, noise=None, num_steps=None):
        pad, k, v = prefix_cache(self.model, images, img_masks, lang_tokens, lang_masks, state)
        if list(k.shape) != self.meta["prefix_k_shape"]:
            raise ValueError(f"prefix K/V shape {list(k.shape)} != engine's {self.meta['prefix_k_shape']}")
        if noise is None:
            noise = self.model.sample_noise((state.shape[0], self.cfg.chunk_size, self.cfg.max_action_dim),
                                            state.device)
        pad_i = pad.to(torch.int32)

        def step(x_t, t):
            return self.engine(x_t=x_t, timestep=t, prefix_pad=pad_i, prefix_k=k, prefix_v=v)["v_t"].float()

        return euler_integrate(step, noise.float(), num_steps or self.cfg.num_steps)
