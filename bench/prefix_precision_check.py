r"""Is an fp16 VLM prefix numerically safe? And is the measured 3.9x speedup real at this clock?

WHY THIS EXISTS. `bench/emc_precision_grid.sh` measured the prefix at ~3.9x faster in float16 than
float32 (204.8 -> 52.7 ms at gpu1300), far more than the 2x byte reduction explains -- so float32 is
probably missing tensor cores entirely. That would move the operating point to `gpu1300 + float16 +
emc2133` at 60.8 ms, d=2 at both 20 and 30 Hz, rough E_succ ~340 J against the best measured 355 J.
CLAUDE.md records it as the largest unclaimed win in the project and refuses to adopt it for one
reason: there is NO ACCURACY CHECK on an fp16 prefix, because MPS aborts on mixed-dtype matmul (B6).

WHAT THE RIGHT BAR IS, AND IT IS NOT FLOAT32. The shipped checkpoint already runs its VLM in
**bfloat16**. bf16 has fp32's exponent range but only 8 mantissa bits; fp16 has 10 mantissa bits but
a far narrower range. So fp16 is MORE precise and LESS safe than what is already deployed, and the
failure mode to fear is overflow, not rounding. That makes the decisive comparison fp16-vs-bf16, not
fp16-vs-fp32: if fp16's deviation from an fp32 reference is no worse than bf16's, then fp16 is at
least as numerically sound as the precision the policy ships in, and the accuracy objection is
answered without a single rollout.

WHAT THIS STRUCTURALLY CANNOT SEE. This is a numerical check on the prefix, not a task result.
It uses random inputs (as the latency bench does), so it exercises the arithmetic and not the
distribution a real image induces. A PASS here says "fp16 does not break the prefix's numerics"; it
does NOT say "fp16 preserves success", and the project's own standing warning applies --
self-consistency cannot tell a good action from a confident wrong one (`sim/knob_screen.py`), which
GLUESTICK then demonstrated by closing 75% of the output gap and recovering 0% of the success.
The asymmetry that makes this worth running anyway: a LARGE deviation would be decisive evidence of
damage, and a deviation at or below the already-shipped bf16 level leaves nothing for a rollout to
find. The success check still belongs on `sim/libero_rollout.py --dtype float16`.

PRE-STATED GATES.
  G-1  NO OVERFLOW. Every fp16 output tensor is finite. fp16's max is 65504 and attention logits
       are where VLMs blow past it; one inf fails this outright and the knob is dead on the spot.
  G-2  NO WORSE THAN SHIPPED. fp16's relative deviation from the fp32 reference is <= bf16's, on
       both the vision tower and the truncated text stack. PASS means fp16 is at least as sound as
       the precision the checkpoint already uses, so the B6 objection is answered.
  G-3  THE SPEEDUP IS REAL. fp16 is at least 2x faster than fp32 at this clock. The 2x floor is
       what the byte reduction alone would buy; the claim being checked is 3.9x, and anything at or
       below 2x means the earlier figure was an artifact of a cold cache or a mis-set clock.

RUN (AGX, lw310 venv, no sudo needed -- it changes no power state):
    ~/lw310/bin/python bench/prefix_precision_check.py
"""

import argparse
import statistics
import time

import torch
from transformers import AutoModelForImageTextToText

MODEL = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"


def build(model_id, dtype, layers, dev):
    try:
        m = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype)
    except TypeError:                      # transformers 4.x spells it torch_dtype
        m = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype)
    m = m.to(dev).eval()
    vm, tm = m.model.vision_model, m.model.text_model
    tm.layers = tm.layers[:layers]         # SmolVLA runs only the first num_vlm_layers
    return m, vm, tm


def rel_err(got, ref):
    """Relative Frobenius deviation against the fp32 reference, computed in fp32."""
    g, r = got.float(), ref.float()
    return float((g - r).norm() / r.norm().clamp(min=1e-12))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODEL)
    p.add_argument("--res", type=int, default=512)
    p.add_argument("--n-images", type=int, default=2)
    p.add_argument("--text-tokens", type=int, default=20)
    p.add_argument("--vlm-layers", type=int, default=16)
    p.add_argument("--rounds", type=int, default=12)
    a = p.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={dev} torch={torch.__version__}")
    if dev == "cuda":
        print(f"gpu={torch.cuda.get_device_name(0)}")

    # Shapes exactly as bench/smolvlm_prefix_bench.py builds them, so the latency numbers here are
    # comparable to the 204.8/52.7 ms figures this script is checking.
    ref_m, ref_vm, ref_tm = build(a.model, torch.float32, a.vlm_layers, dev)
    patch = int(ref_vm.config.patch_size)
    shuffle = int(getattr(ref_m.model.config, "scale_factor", 1))
    per_img = (a.res // patch) ** 2 // (shuffle ** 2)
    seq = a.n_images * per_img + a.text_tokens + 1
    hidden = int(ref_tm.config.hidden_size)
    print(f"res={a.res} patch={patch} shuffle={shuffle} -> {per_img} tok/image, "
          f"prefix seq_len={seq}, text layers={len(ref_tm.layers)}")

    gen = torch.Generator().manual_seed(0)
    px32 = torch.rand(a.n_images, 3, a.res, a.res, generator=gen)
    emb32 = torch.rand(1, seq, hidden, generator=gen)

    def run(vm, tm, dtype):
        px, emb = px32.to(dev, dtype), emb32.to(dev, dtype)
        with torch.inference_mode():
            v = vm(pixel_values=px).last_hidden_state
            t = tm(inputs_embeds=emb, use_cache=True).last_hidden_state
        if dev == "cuda":
            torch.cuda.synchronize()
        return v, t

    def timed(vm, tm, dtype):
        px, emb = px32.to(dev, dtype), emb32.to(dev, dtype)
        out = []
        for i in range(a.rounds):
            t0 = time.perf_counter()
            with torch.inference_mode():
                vm(pixel_values=px)
                tm(inputs_embeds=emb, use_cache=True)
            if dev == "cuda":
                torch.cuda.synchronize()
            if i:                           # discard warm-up
                out.append((time.perf_counter() - t0) * 1000.0)
        return statistics.median(out)

    v_ref, t_ref = run(ref_vm, ref_tm, torch.float32)
    l32 = timed(ref_vm, ref_tm, torch.float32)
    print(f"\nfp32 reference: vision {tuple(v_ref.shape)}, text {tuple(t_ref.shape)}, "
          f"L_med {l32:.1f} ms")
    del ref_m, ref_vm, ref_tm
    if dev == "cuda":
        torch.cuda.empty_cache()

    rows = {}
    for name, dt in (("float16", torch.float16), ("bfloat16", torch.bfloat16)):
        m, vm, tm = build(a.model, dt, a.vlm_layers, dev)
        v, t = run(vm, tm, dt)
        rows[name] = {
            "vision": rel_err(v, v_ref), "text": rel_err(t, t_ref),
            "finite": bool(torch.isfinite(v).all() and torch.isfinite(t).all()),
            "vmax": float(v.float().abs().max()), "tmax": float(t.float().abs().max()),
            "lat": timed(vm, tm, dt),
        }
        del m, vm, tm
        if dev == "cuda":
            torch.cuda.empty_cache()

    print(f"\n  {'dtype':<10} {'vision rel':>11} {'text rel':>10} {'max|out|':>10} "
          f"{'finite':>7} {'L_med ms':>9} {'vs fp32':>8}")
    print(f"  {'float32':<10} {'0 (ref)':>11} {'0 (ref)':>10} "
          f"{max(float(v_ref.abs().max()), float(t_ref.abs().max())):>10.1f} {'yes':>7} "
          f"{l32:>9.1f} {'1.00x':>8}")
    for n, r in rows.items():
        print(f"  {n:<10} {r['vision']:>11.2e} {r['text']:>10.2e} "
              f"{max(r['vmax'], r['tmax']):>10.1f} {'yes' if r['finite'] else 'NO':>7} "
              f"{r['lat']:>9.1f} {l32 / r['lat']:>7.2f}x")

    f16, b16 = rows["float16"], rows["bfloat16"]
    print("\n  G-1 NO OVERFLOW -- every fp16 output finite?")
    print(f"      {'PASS' if f16['finite'] else 'FAIL: fp16 produced inf/nan. The knob is dead; fp16 overflows this prefix.'}"
          f"   (fp16 max representable 65504; largest |output| seen {max(f16['vmax'], f16['tmax']):.1f})")

    print("\n  G-2 NO WORSE THAN SHIPPED -- fp16 deviation <= bf16's, the precision already deployed?")
    ok2 = f16["vision"] <= b16["vision"] and f16["text"] <= b16["text"]
    print(f"      vision  fp16 {f16['vision']:.2e}  vs  bf16 {b16['vision']:.2e}  "
          f"({'fp16 better' if f16['vision'] <= b16['vision'] else 'fp16 WORSE'})")
    print(f"      text    fp16 {f16['text']:.2e}  vs  bf16 {b16['text']:.2e}  "
          f"({'fp16 better' if f16['text'] <= b16['text'] else 'fp16 WORSE'})")
    if ok2 and f16["finite"]:
        print("      -> G-2 PASS. fp16 is at least as numerically sound as the bf16 the checkpoint\n"
              "         already ships, so B6's accuracy objection does not block adopting it. A\n"
              "         rollout should still confirm success; this bounds what it can find.")
    else:
        print("      -> G-2 FAIL. fp16 deviates more than the shipped bf16, so the speedup is NOT\n"
              "         free and needs a success measurement before anything adopts it.")

    print("\n  G-3 THE SPEEDUP IS REAL -- fp16 at least 2x faster than fp32 at this clock?")
    sp = l32 / f16["lat"]
    print(f"      measured {sp:.2f}x ({l32:.1f} -> {f16['lat']:.1f} ms).  "
          f"{'PASS' if sp >= 2.0 else 'FAIL: the earlier 3.9x does not reproduce here.'}")
    if sp >= 3.0:
        print("      Above 3x, so the byte reduction alone cannot explain it and the fp32 path is\n"
              "      very likely missing tensor cores -- which is the reported mechanism.")


if __name__ == "__main__":
    main()
