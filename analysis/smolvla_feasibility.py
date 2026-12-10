"""SmolVLA feasibility on the Jetson: latency, memory and power per setting.

Synthetic inputs (no dataset or arm needed). Calls the model's sample_actions
directly so we skip feature-name plumbing. Times the VLM prefix pass on its own
and the full chunk at several flow-matching step counts.

Usage (on the Jetson, MAXN already set, no sudo):
  python analysis/smolvla_feasibility.py --out results/smolvla_feasibility.csv
"""
import argparse, csv, os, re, statistics, subprocess, tempfile, time
import torch

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, make_att_2d_masks


AGX_MODULE_RAILS = ("VDD_GPU_SOC", "VDD_CPU_CV", "VIN_SYS_5V0")  # same sum as bench/chunk_bench.py


def rails(path, t0, t1):
    """Mean mW per tegrastats rail between wall-clock t0 and t1."""
    out = {}
    with open(path) as f:
        for line in f:
            m = re.match(r"^(\d\d-\d\d-\d{4} \d\d:\d\d:\d\d)", line)
            if not m:
                continue
            ts = time.mktime(time.strptime(m.group(1), "%m-%d-%Y %H:%M:%S"))
            if not (t0 <= ts <= t1):
                continue
            vals = {n: int(c) for n, c in re.findall(r"([A-Z][A-Z0-9_]+) (\d+)mW/\d+mW", line)}
            if all(r in vals for r in AGX_MODULE_RAILS):
                vals["AGX_MODULE"] = sum(vals[r] for r in AGX_MODULE_RAILS)
            for name, cur in vals.items():
                out.setdefault(name, []).append(cur)
    return {k: statistics.mean(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="lerobot/smolvla_base")
    ap.add_argument("--out", default="results/smolvla_feasibility.csv")
    ap.add_argument("--steps", default="1,2,4,10")
    ap.add_argument("--cams", default="1,2")
    ap.add_argument("--dtype", default="native", choices=["native", "trt_fp16_expert"], help="SmolVLA as shipped: VLM and expert in bf16, projections in fp32")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--engine-dir", default="", help="TensorRT expert engine dir (runtime/trt_smolvla.py); chunk runs use it")
    ap.add_argument("--tag", default="", help="power state label, e.g. MAXN_gpu1300")
    ap.add_argument("--board", default="agx_orin", help="board the row was measured on")
    ap.add_argument("--rep", type=int, default=0, help="replicate index; the AGX grid has none")
    ap.add_argument("--load-seconds", type=float, default=0,
                    help="pure load generator for bench/rail_split.py: run one config in a loop "
                         "for this long, measure nothing, write nothing")
    ap.add_argument("--load-run", default="chunk_k1", help="which config --load-seconds drives")
    ap.add_argument("--repeat-minutes", type=float, default=0,
                    help="thermal drift: keep the built model and repeat the measurement for this "
                         "long, one row per pass, rep carrying elapsed minutes. Every other "
                         "latency figure in this project comes from a window under 15 s.")
    a = ap.parse_args()

    dev = "cuda"
    dt = torch.float32  # inputs; the model casts internally
    pol = SmolVLAPolicy.from_pretrained(a.repo).to(dev).eval()
    model, cfg = pol.model, pol.config
    hybrid = None
    if a.engine_dir:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from runtime.trt_smolvla import TRTSmolVLA
        hybrid = TRTSmolVLA(pol, a.engine_dir)
        a.dtype = "trt_fp16_expert"
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    H, W = cfg.resize_imgs_with_padding

    log, tegra, t_idle0, t_idle1 = None, None, 0.0, 0.0
    if not a.load_seconds:
        log = tempfile.NamedTemporaryFile(prefix="tegra_", suffix=".log", delete=False).name
        tegra = subprocess.Popen(["tegrastats", "--interval", "100", "--logfile", log])
        time.sleep(2)
        t_idle0 = time.time(); time.sleep(5); t_idle1 = time.time()

    rows = []
    for ncam in [int(x) for x in a.cams.split(",")]:
        imgs = [torch.rand(1, 3, H, W, device=dev, dtype=dt) * 2 - 1 for _ in range(ncam)]
        masks = [torch.ones(1, dtype=torch.bool, device=dev) for _ in range(ncam)]
        tok = torch.randint(0, 1000, (1, cfg.tokenizer_max_length), device=dev)
        tmask = torch.ones_like(tok, dtype=torch.bool)
        state = torch.zeros(1, cfg.max_state_dim, device=dev, dtype=dt)

        def prefix():
            e, pm, am = model.embed_prefix(imgs, masks, tok, tmask, state=state)
            m2 = make_att_2d_masks(pm, am)
            pos = torch.cumsum(pm, dim=1) - 1
            model.vlm_with_expert.forward(attention_mask=m2, position_ids=pos, past_key_values=None,
                                          inputs_embeds=[e, None], use_cache=cfg.use_cache)

        configs = [("prefix_only", 0, prefix)]
        for k in [int(x) for x in a.steps.split(",")]:
            def full(k=k):
                cfg.num_steps = k
                model.config.num_steps = k
                noise = torch.randn(1, cfg.chunk_size, cfg.max_action_dim, device=dev, dtype=dt)
                if hybrid is not None:
                    hybrid.sample_actions(imgs, masks, tok, tmask, state, noise=noise, num_steps=k)
                else:
                    model.sample_actions(imgs, masks, tok, tmask, state, noise=noise)
            configs.append((f"chunk_k{k}", k, full))

        if a.load_seconds:
            # Hold the board under a steady, representative load while rail_split.py samples it.
            # Measuring here too would mean two tegrastats processes fighting over the same device.
            drive = dict((n, f) for n, _, f in configs)[a.load_run]
            end = time.time() + a.load_seconds
            with torch.no_grad():
                while time.time() < end:
                    drive()
                torch.cuda.synchronize()
            print(f"load done: {a.load_run} for {a.load_seconds}s", flush=True)
            return

        t_start = time.time()
        sweep_pass = 0
        while True:
          for name, k, fn in configs:
            torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                for _ in range(a.warmup):
                    fn()
                torch.cuda.synchronize()
                lat = []
                t0 = time.time()
                for _ in range(a.iters):
                    s = time.perf_counter(); fn(); torch.cuda.synchronize()
                    lat.append((time.perf_counter() - s) * 1e3)
                t1 = time.time()
            lat.sort()
            r = {"tag": a.tag, "board": a.board, "rep": a.rep, "run": name, "cams": ncam, "k": k, "dtype": a.dtype, "params_M": round(n_params, 1),
                 "lat_med_ms": round(statistics.median(lat), 1), "lat_p90_ms": round(lat[int(0.9 * len(lat)) - 1], 1),
                 "peak_mem_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2), "window_s": round(t1 - t0, 1)}
            for rail, mw in rails(log, t0, t1).items():
                r[f"busy_{rail}_mW"] = round(mw)
            if a.repeat_minutes:
                r["rep"] = round((time.time() - t_start) / 60.0, 2)
            rows.append(r)
            print(r, flush=True)
          sweep_pass += 1
          if not a.repeat_minutes or (time.time() - t_start) / 60.0 >= a.repeat_minutes:
              break

    tegra.terminate()
    for rail, mw in rails(log, t_idle0, t_idle1).items():
        for r in rows:
            r[f"idle_{rail}_mW"] = round(mw)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    new = not os.path.exists(a.out)
    # An existing file's header wins, so appending can never misalign. Otherwise derive the
    # columns from the rows themselves: the Nano reports VDD_IN / VDD_CPU_GPU_CV / VDD_SOC, and a
    # fixed AGX list silently dropped all three through extrasaction="ignore".
    lead = ["tag", "board", "rep", "run", "cams", "k", "dtype", "params_M",
            "lat_med_ms", "lat_p90_ms", "peak_mem_GB", "window_s"]
    if new:
        seen = dict.fromkeys(k for r in rows for k in r)
        fields = lead + [k for k in seen if k not in lead]
    else:
        with open(a.out, newline="") as fh:
            fields = next(csv.reader(fh))
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)
    print("wrote", a.out, "tegrastats log:", log)


if __name__ == "__main__":
    main()
