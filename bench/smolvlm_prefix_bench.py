r"""SmolVLM2 prefix latency on a Jetson, with no lerobot in the way.

WHY THIS AND NOT THE REAL POLICY. Step 2 of docs/checkpoint_2026-11-30.md needs `L(K=1)` for
SmolVLA on a Jetson, to check that the measured delay lands inside the ~500 ms flat region found in
sim. Running the actual policy on either board is blocked: NVIDIA's CUDA torch wheels for JetPack 6
are Python 3.10 only, LeRobot requires 3.12, and `jetson/lerobot_py310.patch` deliberately excludes
SmolVLA because "the other policies pull in code that needs newer torch". No cp312 CUDA wheel exists
for JP6.2 either. Porting SmolVLA to 3.10 is a real job with real risk.

What is NOT blocked is the part that dominates the number. On the Mac the decomposition is
`L = prefix + per_step * K` with the prefix at 282 of 311 ms, i.e. **91% of L at K=1**, and the
prefix is the SmolVLM2 forward pass -- vision encoder plus the text-model prefill that fills the KV
cache. That runs under plain `transformers` on Python 3.10. So this measures the dominant term
directly and treats it as a **lower bound** on L:

    L >= prefix        and, using the Mac's 91% split as an estimate,  L ~ prefix / 0.91

The estimate is labelled as one everywhere it appears. If the prefix alone exceeds 500 ms the answer
is settled without needing the action expert at all.

WHAT IT CANNOT SEE. The action expert's per-step cost, which is the K-dependent term; the Mac's
29 ms/step does not transfer because the expert is compute-bound while the prefix is
memory-bandwidth-bound, and the two scale differently across devices. It also cannot see power:
`tegrastats` rails need sudo, which is not available passwordless on the AGX, so this is latency
only. And `smolvla_libero` fine-tunes the VLM, so its weights differ from the stock checkpoint --
the shapes and the compute are identical, which is what a latency measurement depends on.

BOARD STATE. This script changes nothing: no power mode, no clocks, no fan. It records the mode and
clock it found so the row carries its provenance, and therefore has nothing to restore. It takes
/tmp/lw_gpu.lock because it loads the GPU, per the repo rule.

  ~/lw310/bin/python smolvlm_prefix_bench.py --res 512 --rounds 6
"""

import argparse
import csv
import fcntl
import json
import time
from pathlib import Path

import numpy as np
import torch

LOCK = "/tmp/lw_gpu.lock"
FIELDS = ["board", "model", "dtype", "res", "n_images", "vlm_layers", "seq_len", "rounds",
          "prefix_med_ms", "prefix_iqr_ms", "prefix_min_ms", "vision_ms", "text_ms",
          "d_at_20hz", "d_at_30hz", "l_est_ms", "pmode", "gpu_hz", "temp_c",
          "torch", "transformers", "ts"]


def read_first(path, default=""):
    # Broad except on purpose: some Jetson thermal zones read back empty or raise a decode error
    # rather than an OSError, and provenance must never be able to lose a completed measurement.
    try:
        return Path(path).read_text().strip()
    except Exception:
        return default


def read_int(path):
    v = read_first(path, "")
    try:
        return int(v)
    except ValueError:
        return None


def provenance():
    pmode = read_first("/var/lib/nvpmodel/status", "unknown").replace("pmode:", "").strip()
    gpu_hz = ""
    for p in Path("/sys/devices/platform").glob("**/devfreq/*.gpu/cur_freq"):
        gpu_hz = read_first(p)
        break
    temps = [t for p in Path("/sys/devices/virtual/thermal").glob("thermal_zone*/temp")
             if (t := read_int(p)) is not None]
    temp_c = max(temps) / 1000.0 if temps else float("nan")
    return pmode, gpu_hz, round(temp_c, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
                   help="the cached one on the AGX. The policy's config names this as its VLM "
                        "backbone; the fine-tune changes weights, not shapes.")
    p.add_argument("--res", type=int, nargs="+", default=[512],
                   help="square input size; 512 is what SmolVLA pads to")
    p.add_argument("--n-images", type=int, default=2, help="SmolVLA feeds two cameras")
    p.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    p.add_argument("--vlm-layers", type=int, default=16,
                   help="text layers SmolVLA actually runs (its num_vlm_layers); the backbone "
                        "ships 32 and the policy uses the first 16")
    p.add_argument("--text-tokens", type=int, default=20,
                   help="language tokens in the prompt; the LIBERO task strings are ~20")
    p.add_argument("--rounds", type=int, default=6,
                   help="interleaved passes; the first is discarded as warm-up. Cells are visited "
                        "round-robin for the same reason sim/knob_screen.py does it -- measuring "
                        "one cell to completion lets thermal drift alias onto the knob.")
    p.add_argument("--board", default="agx_orin", choices=["agx_orin", "orin_nano"],
                   help="rows from the two boards must never be pooled")
    p.add_argument("--out", default="results/smolvlm_prefix.csv")
    a = p.parse_args()

    lock = open(LOCK, "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit(f"{LOCK} is held: another GPU job is running. A benchmark and a probe "
                         f"sharing the GPU silently contaminated a grid once.")

    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    dtype = getattr(torch, a.dtype)
    print(f"transformers {transformers.__version__}  torch {torch.__version__}  "
          f"cuda {torch.cuda.is_available()}")
    # `dtype=` is the transformers 5.x name; 4.x wants `torch_dtype=`. The board is pinned to 4.55
    # by torch 2.4, the Mac runs 5.22, and this script has to load on both.
    try:
        model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=dtype)
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(a.model, torch_dtype=dtype)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev).eval()

    # DO NOT GO THROUGH THE PROCESSOR. Its defaults are `size={'longest_edge': 2048}` with
    # `do_image_splitting=True` and `max_image_size=512`, so it upscales each camera frame to 2048
    # and splits it into 17 tiles of 512. That measured 3405 ms on the AGX and was *identical* at
    # every requested resolution, because the resolution never reached the model. SmolVLA does not
    # use that path at all: `prepare_images` calls `resize_with_pad(img, 512, 512)` and hands the
    # vision tower exactly ONE tile per camera. Feeding the modules directly is the only way to
    # measure the workload the policy actually runs.
    vm, tm = model.model.vision_model, model.model.text_model
    patch = int(vm.config.patch_size)
    shuffle = int(getattr(model.model.config, "scale_factor", 1))
    # SmolVLA uses only the first `num_vlm_layers` of the backbone's text layers (16 of 32 here),
    # and truncating the list is how the policy itself does it.
    had_layers = len(tm.layers)
    tm.layers = tm.layers[:a.vlm_layers]
    print(f"vision tower {vm.config.image_size}px patch{patch} shuffle{shuffle}; "
          f"text layers {had_layers} -> {len(tm.layers)} (SmolVLA's num_vlm_layers)")

    gen = torch.Generator().manual_seed(0)
    batches = {}
    for res in a.res:
        px = torch.rand(a.n_images, 3, res, res, generator=gen).to(dev, dtype)
        # Vision tokens per image: (res/patch)^2, reduced by the connector's pixel shuffle.
        per_img = (res // patch) ** 2 // (shuffle ** 2)
        seq = a.n_images * per_img + a.text_tokens + 1          # +1 for SmolVLA's state token
        emb = torch.rand(1, seq, int(tm.config.hidden_size), generator=gen).to(dev, dtype)
        batches[res] = (px, emb, seq)
        print(f"  res={res}: {per_img} tokens/image, prefix seq_len={seq}")

    def once(b):
        px, emb, _ = b
        t0 = time.perf_counter()
        with torch.inference_mode():
            vm(pixel_values=px)
            tm(inputs_embeds=emb, use_cache=True)
        if dev == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0

    def split_once(b):
        """Vision and text halves separately, for the decomposition."""
        px, emb, _ = b
        out = []
        for fn in (lambda: vm(pixel_values=px), lambda: tm(inputs_embeds=emb, use_cache=True)):
            t0 = time.perf_counter()
            with torch.inference_mode():
                fn()
            if dev == "cuda":
                torch.cuda.synchronize()
            out.append((time.perf_counter() - t0) * 1000.0)
        return out

    samples = {res: [] for res in a.res}
    for rnd in range(a.rounds):
        for res in a.res:
            t = once(batches[res])
            if rnd:
                samples[res].append(t)
        print(f"  round {rnd}{' (warm-up, discarded)' if not rnd else ''}")

    splits = {res: split_once(batches[res]) for res in a.res}   # one pass each, for the split
    pmode, gpu_hz, temp_c = provenance()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists() or out.stat().st_size == 0
    if not new:
        have = out.open().readline().strip().split(",")
        if have != FIELDS:
            raise SystemExit(f"{out} has columns {have}, this run writes {FIELDS}")
    f = out.open("a", newline="")
    w = csv.DictWriter(f, FIELDS)
    if new:
        w.writeheader()

    print(f"\nboard={a.board} pmode={pmode} gpu_hz={gpu_hz} temp={temp_c}C dtype={a.dtype}")
    print(f"{'res':>5} {'prefix_med':>11} {'iqr':>7} {'vision':>8} {'text':>7} "
          f"{'d@20Hz':>7} {'d@30Hz':>7} {'L_est':>8}")
    for res in a.res:
        s = sorted(samples[res])
        med = float(np.median(s))
        iqr = float(np.subtract(*np.percentile(s, [75, 25])))
        # L_est uses the Mac's 91% prefix share. An ESTIMATE, not a measurement.
        l_est = med / 0.91
        vis_ms, txt_ms = splits[res]
        row = dict(board=a.board, model=a.model, dtype=a.dtype, res=res, n_images=a.n_images,
                   vlm_layers=a.vlm_layers, seq_len=batches[res][2], rounds=a.rounds - 1,
                   prefix_med_ms=round(med, 1), prefix_iqr_ms=round(iqr, 1),
                   prefix_min_ms=round(min(s), 1), vision_ms=round(vis_ms, 1),
                   text_ms=round(txt_ms, 1),
                   d_at_20hz=int(np.ceil(l_est / 50.0)), d_at_30hz=int(np.ceil(l_est / 33.3)),
                   l_est_ms=round(l_est, 1), pmode=pmode, gpu_hz=gpu_hz, temp_c=temp_c,
                   torch=torch.__version__, transformers=transformers.__version__,
                   ts=time.strftime("%Y%m%d_%H%M%S"))
        w.writerow(row)
        print(f"{res:>5} {med:>11.1f} {iqr:>7.1f} {vis_ms:>8.1f} {txt_ms:>7.1f} "
              f"{row['d_at_20hz']:>7} {row['d_at_30hz']:>7} {l_est:>8.1f}")
    f.close()

    print("\nprefix is a LOWER BOUND on L; L_est divides by the Mac's 0.91 prefix share and is an")
    print("estimate. d@20Hz is the sim comparison (flat region is d <= 10); d@30Hz is the real rig.")
    print(json.dumps({"board": a.board, "pmode": pmode, "note": "no board state was changed"}))


if __name__ == "__main__":
    main()
