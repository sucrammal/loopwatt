"""Export SmolVLA's action-expert denoise step to ONNX for TensorRT. Run on the Jetson in ~/lw_vla.

  python export/export_smolvla_expert.py --cams 2 --out export/engines/smolvla_expert_2cam
  /usr/src/tensorrt/bin/trtexec --onnx=export/engines/smolvla_expert_2cam/expert.onnx \
      --saveEngine=export/engines/smolvla_expert_2cam/expert_fp16.plan --fp16 --skipInference

Exports an fp32 copy of the expert (TensorRT has no bf16 in 8.6; --fp16 lets it pick fp16 kernels).
Writes meta.json (shapes) and sample.pt (inputs + PyTorch reference outputs) for the equivalence check.
"""
import argparse
import copy
import inspect
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.trt_smolvla import ExpertStep, StaticKV, patch_for_export, prefix_cache  # noqa: E402

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402

# torch >= 2.9 defaults to the dynamo exporter, which needs onnxscript and emits a different
# graph. export/export_onnx.py already pins the old path; match it, or the Nano engine would be
# built from a different graph than the AGX's and the comparison would be meaningless.
EXPORT_KW = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}


def synthetic_inputs(cfg, cams, dev, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    H, W = cfg.resize_imgs_with_padding
    imgs = [torch.rand(1, 3, H, W, device=dev, generator=g) * 2 - 1 for _ in range(cams)]
    masks = [torch.ones(1, dtype=torch.bool, device=dev) for _ in range(cams)]
    tok = torch.randint(0, 1000, (1, cfg.tokenizer_max_length), device=dev, generator=g)
    tmask = torch.ones_like(tok, dtype=torch.bool)
    tmask[:, cfg.tokenizer_max_length // 2:] = False  # realistic: instruction shorter than the max length
    state = torch.randn(1, cfg.max_state_dim, device=dev, generator=g) * 0.1
    return imgs, masks, tok, tmask, state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="lerobot/smolvla_base")
    ap.add_argument("--cams", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"

    pol = SmolVLAPolicy.from_pretrained(a.repo).to(dev).eval()
    model, cfg = pol.model, pol.config
    inputs = synthetic_inputs(cfg, a.cams, dev)
    with torch.no_grad():
        pad, k, v = prefix_cache(model, *inputs)  # native (bf16 VLM)
        x_t = torch.randn(1, cfg.chunk_size, cfg.max_action_dim, device=dev)
        t = torch.full((1,), 0.7, device=dev)
        # reference 1: the shipped model, unpatched, bf16 cache
        ref_native = model.denoise_step(prefix_pad_masks=pad, past_key_values=StaticKV(k.unbind(0), v.unbind(0)),
                                        x_t=x_t, timestep=t).float()

    patch_for_export()
    m32 = copy.deepcopy(model).float().eval()
    step = ExpertStep(m32).eval()
    k32, v32, pad_i = k.float(), v.float(), pad.to(torch.int32)
    with torch.no_grad():
        ref_f32 = step(x_t, t, pad_i, k32, v32)
    print("patched fp32 vs native bf16: max abs diff", (ref_f32 - ref_native).abs().max().item(),
          " ref scale", ref_native.abs().max().item())

    onnx_path = out / "expert.onnx"
    torch.onnx.export(step, (x_t, t, pad_i, k32, v32), str(onnx_path), opset_version=17,
                      input_names=["x_t", "timestep", "prefix_pad", "prefix_k", "prefix_v"], output_names=["v_t"],
                      do_constant_folding=True, **EXPORT_KW)
    meta = {"repo": a.repo, "cams": a.cams, "chunk_size": cfg.chunk_size, "max_action_dim": cfg.max_action_dim,
            "prefix_len": int(pad.shape[1]), "prefix_k_shape": list(k.shape), "attention_mode": cfg.attention_mode,
            "num_vlm_layers": cfg.num_vlm_layers, "onnx_mb": round(onnx_path.stat().st_size / 1e6, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    torch.save({"inputs": [x.cpu() if torch.is_tensor(x) else [y.cpu() for y in x] for x in inputs],
                "x_t": x_t.cpu(), "t": t.cpu(), "pad": pad.cpu(), "k": k.cpu(), "v": v.cpu(),
                "ref_native": ref_native.cpu(), "ref_f32": ref_f32.cpu()}, out / "sample.pt")
    print("wrote", onnx_path, meta)


if __name__ == "__main__":
    main()
