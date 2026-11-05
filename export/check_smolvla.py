"""Check the SmolVLA expert engine against PyTorch: one step, then a whole chunk (same noise).

  python export/check_smolvla.py --dir export/engines/smolvla_expert_2cam
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.trt_smolvla import TRTSmolVLA  # noqa: E402

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--precision", default="fp16")
    ap.add_argument("--steps", default="1,4,10")
    a = ap.parse_args()
    s = torch.load(Path(a.dir) / "sample.pt")
    pol = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base").to("cuda").eval()
    hy = TRTSmolVLA(pol, a.dir, a.precision)
    c = lambda x: x.cuda()  # noqa: E731
    out = hy.engine(x_t=c(s["x_t"]), timestep=c(s["t"]), prefix_pad=c(s["pad"]).to(torch.int32),
                    prefix_k=c(s["k"]).float(), prefix_v=c(s["v"]).float())["v_t"].float().cpu()
    print(f"one step  rel err vs fp32 torch {rel(out, s['ref_f32']):.4f}   vs shipped bf16 {rel(out, s['ref_native']):.4f}"
          f"   (fp32 torch vs bf16: {rel(s['ref_f32'], s['ref_native']):.4f})   max abs {(out - s['ref_native']).abs().max():.4f}")
    imgs, masks, tok, tmask, state = s["inputs"]
    imgs, masks = [c(x) for x in imgs], [c(x) for x in masks]
    tok, tmask, state = c(tok), c(tmask), c(state)
    cfg = pol.config
    for k in [int(x) for x in a.steps.split(",")]:
        torch.manual_seed(1)
        noise = torch.randn(1, cfg.chunk_size, cfg.max_action_dim, device="cuda")
        cfg.num_steps = k
        with torch.no_grad():
            ref = pol.model.sample_actions(imgs, masks, tok, tmask, state, noise=noise.clone()).float()
            trt_a = hy.sample_actions(imgs, masks, tok, tmask, state, noise=noise.clone(), num_steps=k)
        ad = cfg.action_feature.shape[0] if cfg.action_feature is not None else 6
        r, t = ref[..., :ad], trt_a[..., :ad]
        print(f"chunk K={k:<2} rel err {rel(t, r):.4f}   max abs {(t - r).abs().max():.4f}   action scale {r.abs().max():.3f}")


if __name__ == "__main__":
    main()
