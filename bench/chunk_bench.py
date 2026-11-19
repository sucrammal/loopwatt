"""P1 latency grid + complete-chunk power for Diffusion Policy (PyTorch or TensorRT engine). See docs/P1_guide.md §3 (Tables A and B).

Runs a Diffusion Policy with RANDOM weights. Latency and power depend on the architecture and input
shapes, not on the weights, so this runs before any policy is trained. Shapes must match the frozen P1
config (2 cameras at 640x480, resized in-model, horizon 64, 2 observation steps).

This script does NOT change the power state. Set the nvpmodel mode / GPU clock first, then pass
a --tag describing it. One invocation = one power state.

Per K it records:
  busy  - back-to-back inferences: latency L (median, p99) and average power P_busy
  duty  - per T_a: infer, then sleep until the chunk would end (T_a * dt). Measured average power over
          complete chunks, including the idle tail and however long the GPU takes to drop to idle.
Plus one idle window (nothing running) for P_idle.

Power comes from tegrastats (VDD_IN by default). Without tegrastats (e.g. on a Mac), power columns are
empty and only latency is recorded, which is enough to test the harness.

Example (Jetson):
  python bench/chunk_bench.py --device cuda --tag 15W_gpu612 --ks 4 8 16 --ta 8 16 32
  python bench/chunk_bench.py --device cuda --tag 15W_gpu612 --ks 4 8 16 --ta 8 16 32 \
      --engine tensorrt --engine-dir export/engines/dp_h64_r240x320   # engines from export/
"""

import argparse
import csv
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

RAIL_RE = re.compile(r"(\w+) (\d+)mW/(\d+)mW")
GPU_TEMP_RE = re.compile(r"(?i)\b(?:gpu|tj)@(-?[\d.]+)C")  # AGX often omits gpu@; tj = hottest junction
# Orin Nano reports VDD_IN (whole board). AGX Orin has no VDD_IN; its module rails are summed instead.
AGX_MODULE_RAILS = ("VDD_GPU_SOC", "VDD_CPU_CV", "VIN_SYS_5V0")
N_OBS_STEPS = 2


class Tegrastats:
    """Samples tegrastats in a background thread. Each sample is (t, {rail: mW}, gpu_temp_c)."""

    def __init__(self, interval_ms: int = 20):
        self.available = shutil.which("tegrastats") is not None
        self.interval_ms = interval_ms
        self.samples: list[tuple[float, dict[str, int], float | None]] = []
        self._proc = None

    def start(self):
        if not self.available:
            return
        self._proc = subprocess.Popen(
            ["tegrastats", "--interval", str(self.interval_ms)], stdout=subprocess.PIPE, text=True
        )
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        for line in self._proc.stdout:
            rails = {name: int(cur) for name, cur, _avg in RAIL_RE.findall(line)}
            if all(r in rails for r in AGX_MODULE_RAILS):
                rails["AGX_MODULE"] = sum(rails[r] for r in AGX_MODULE_RAILS)
            temp = GPU_TEMP_RE.search(line)
            if rails:
                self.samples.append((time.perf_counter(), rails, float(temp.group(1)) if temp else None))

    def stop(self):
        if self._proc:
            self._proc.terminate()
            self._proc.wait()

    def mean_mw(self, t0: float, t1: float, rail: str) -> float | None:
        vals = [r[rail] for t, r, _ in self.samples if t0 <= t <= t1 and rail in r]
        return round(statistics.fmean(vals), 1) if vals else None

    def mean_temp(self, t0: float, t1: float) -> float | None:
        vals = [c for t, _, c in self.samples if t0 <= t <= t1 and c is not None]
        return round(statistics.fmean(vals), 1) if vals else None


def build_policy(args, k: int) -> DiffusionPolicy:
    h, w = args.cam_hw
    input_features = {"observation.state": PolicyFeature(FeatureType.STATE, (6,))}
    for name in ("front", "wrist")[: args.cams]:
        input_features[f"observation.images.{name}"] = PolicyFeature(FeatureType.VISUAL, (3, h, w))
    cfg = DiffusionConfig(
        input_features=input_features,
        output_features={"action": PolicyFeature(FeatureType.ACTION, (6,))},
        n_obs_steps=N_OBS_STEPS,
        horizon=args.horizon,
        n_action_steps=16,
        drop_n_last_frames=args.horizon - 16 - N_OBS_STEPS + 1,
        resize_shape=tuple(args.resize) if args.resize else None,
        crop_ratio=args.crop_ratio,
        crop_shape=tuple(args.crop_shape) if getattr(args, "crop_shape", None) else None,
        noise_scheduler_type="DDIM",
        num_inference_steps=k,
        pretrained_backbone_weights=None,
        device=args.device,
    )
    return DiffusionPolicy(cfg).to(args.device).eval()


def make_batch(args) -> dict[str, torch.Tensor]:
    h, w = args.cam_hw
    batch = {"observation.state": torch.randn(1, N_OBS_STEPS, 6, device=args.device)}
    for name in ("front", "wrist")[: args.cams]:
        batch[f"observation.images.{name}"] = torch.rand(1, N_OBS_STEPS, 3, h, w, device=args.device)
    return batch


def sync(device: str):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def one_chunk(policy, batch, device) -> float:
    t0 = time.perf_counter()
    policy.predict_action_chunk(batch)
    sync(device)
    return time.perf_counter() - t0


# Substrings of the device-tree model string -> the slug we record. Longest match wins, so
# "Orin Nano" is tested before "Orin". Add a line here rather than inventing a slug at the
# command line, so the same board always lands under the same name.
_BOARD_PATTERNS = [
    ("orin nano", "orin_nano"),
    ("orin nx", "orin_nx"),
    ("agx orin", "agx_orin"),
    ("agx xavier", "agx_xavier"),
    ("xavier nx", "xavier_nx"),
]


def detect_board() -> str:
    """Slug for the board this is running on, from the device tree.

    Returns "unknown" rather than guessing. A wrong slug is worse than an absent one: it
    would let two boards' rows pool silently, which is the defect this column exists to stop.
    """
    for path in ("/proc/device-tree/model", "/sys/firmware/devicetree/base/model"):
        try:
            model = Path(path).read_bytes().decode("utf-8", "replace").strip("\x00 \n").lower()
        except OSError:
            continue
        for needle, slug in _BOARD_PATTERNS:
            if needle in model:
                return slug
        return "unknown"
    return "unknown"


def check_out_header(out: Path, fields: list[str]) -> None:
    """Refuse to append rows whose columns do not match the file already on disk.

    csv.DictWriter in append mode writes values in fieldnames order with no header, so
    appending a 19-column row to an 18-column file silently shifts every field after the
    insertion point. That corrupts the whole file rather than one row, and it is invisible
    until something downstream reads nonsense. Fail loudly instead, and say how to fix it.
    """
    if not out.exists() or out.stat().st_size == 0:
        return
    with out.open(newline="") as f:
        header = next(csv.reader(f), [])
    if header != fields:
        missing = [c for c in fields if c not in header]
        extra = [c for c in header if c not in fields]
        raise SystemExit(
            f"{out} has a different header than this script writes.\n"
            f"  on disk: {header}\n"
            f"  writing: {fields}\n"
            + (f"  columns this script adds: {missing}\n" if missing else "")
            + (f"  columns on disk this script no longer writes: {extra}\n" if extra else "")
            + "Appending anyway would shift every later field. Migrate the file first:\n"
              f"  python bench/backfill_board.py {out}\n"
              "or write this run to a new --out and merge once the columns agree."
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--engine", choices=["pytorch", "tensorrt"], default="pytorch")
    p.add_argument("--engine-dir", help="tensorrt: export dir from export/export_onnx.py + build_engines.sh")
    p.add_argument("--precision", default="fp16", help="tensorrt: which built engines to load (fp16 / fp32)")
    p.add_argument("--tag", required=True, help="power state label, e.g. MODE_50W_gpu612 or MAXN_gpumax")
    p.add_argument("--ks", type=int, nargs="+", default=[4, 8, 16])
    p.add_argument("--ta", type=int, nargs="+", default=[8, 16, 32], help="execution horizons for duty runs")
    p.add_argument("--fps", type=float, default=30.0, help="control rate; dt = 1/fps")
    p.add_argument("--cams", type=int, default=2)
    p.add_argument("--cam-hw", type=int, nargs=2, default=[480, 640], help="camera frame size fed to the policy")
    p.add_argument("--resize", type=int, nargs=2, default=[240, 320], help="in-model resize; pass 0 0 for none")
    p.add_argument("--crop-ratio", type=float, default=0.9)
    p.add_argument("--crop-shape", type=int, nargs=2, help="explicit crop (H W), as the trained checkpoints "
                   "use: resize_shape=None, crop_shape=[432,576]. crop_ratio only applies when --resize is set")
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--rail", default="auto",
                   help="tegrastats rail to average; auto = VDD_IN if present, else AGX_MODULE (sum of AGX rails)")
    p.add_argument("--board", default="auto",
                   help="which board these rows were measured on, e.g. agx_orin or orin_nano. "
                        "auto reads the device tree. Rows from different boards must never be pooled: "
                        "the rails differ (AGX_MODULE is the module only, VDD_IN is the whole carrier "
                        "board), so the watts are not comparable even at the same tag.")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--busy-s", type=float, default=20.0)
    p.add_argument("--duty-s", type=float, default=20.0)
    p.add_argument("--idle-s", type=float, default=10.0)
    p.add_argument("--out", default="results/chunk_bench.csv")
    args = p.parse_args()
    if args.resize == [0, 0]:
        args.resize = None
    if args.engine == "tensorrt":
        if not args.engine_dir:
            p.error("--engine tensorrt needs --engine-dir")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from runtime.trt_dp import TRTDiffusionPolicy

    dt = 1.0 / args.fps
    ts = Tegrastats()
    ts.start()
    if args.rail == "auto" and ts.available:
        time.sleep(1.0)
        args.rail = "VDD_IN" if ts.samples and "VDD_IN" in ts.samples[-1][1] else "AGX_MODULE"
    if args.board == "auto":
        args.board = detect_board()
        if args.board == "unknown":
            print("WARNING: could not read the board model from the device tree. Pass --board "
                  "explicitly (e.g. --board agx_orin), or these rows cannot be told apart from "
                  "another board's later.", file=sys.stderr)
    print(f"[board] {args.board}   [rail] {args.rail}")
    batch = make_batch(args)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    engine = "pytorch" if args.engine == "pytorch" else f"tensorrt_{args.precision}"
    common = dict(run_id=run_id, board=args.board, tag=args.tag, engine=engine, device=args.device,
                  horizon=args.horizon,
                  cams=args.cams, cam_hw="x".join(map(str, args.cam_hw)),
                  resize=("x".join(map(str, args.resize)) if args.resize else "none")
                         + (f"_crop{args.crop_shape[0]}x{args.crop_shape[1]}" if args.crop_shape else ""),
                  power_source=f"tegrastats:{args.rail}" if ts.available else "none")
    rows = []

    time.sleep(2.0)
    t0 = time.perf_counter()
    time.sleep(args.idle_s)
    t1 = time.perf_counter()
    p_idle = ts.mean_mw(t0, t1, args.rail)
    rows.append(dict(common, k="", ta="", run="idle", p_mw=p_idle, temp_c=ts.mean_temp(t0, t1)))

    for k in args.ks:
        policy = build_policy(args, k)
        if args.engine == "tensorrt":
            policy = TRTDiffusionPolicy(policy, args.engine_dir, args.precision)  # same K, same shapes, TRT nets
        for _ in range(args.warmup):
            one_chunk(policy, batch, args.device)

        lats = []
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < args.busy_s:
            lats.append(one_chunk(policy, batch, args.device))
        t1 = time.perf_counter()
        lat = statistics.median(lats)
        p99 = sorted(lats)[int(0.99 * (len(lats) - 1))]
        p_busy = ts.mean_mw(t0, t1, args.rail)
        rows.append(dict(common, k=k, ta="", run="busy", lat_med_ms=round(lat * 1e3, 2),
                         lat_p99_ms=round(p99 * 1e3, 2), p_mw=p_busy, n=len(lats), temp_c=ts.mean_temp(t0, t1)))
        print(f"[{args.tag}] K={k:2d} busy: L={lat*1e3:7.1f} ms (p99 {p99*1e3:.1f})  P={p_busy} mW")

        for ta in args.ta:
            if ta + N_OBS_STEPS - 1 > args.horizon:
                print(f"[{args.tag}] skip T_a={ta}: exceeds horizon {args.horizon}")
                continue
            period = ta * dt
            stalls = n = 0
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < args.duty_s:
                start = time.perf_counter()
                if one_chunk(policy, batch, args.device) > period:
                    stalls += 1
                rest = period - (time.perf_counter() - start)
                if rest > 0:
                    time.sleep(rest)
                n += 1
            t1 = time.perf_counter()
            p_duty = ts.mean_mw(t0, t1, args.rail)
            rows.append(dict(common, k=k, ta=ta, run="duty", lat_med_ms=round(lat * 1e3, 2),
                             lat_p99_ms=round(p99 * 1e3, 2), p_mw=p_duty, n=n, stalls=stalls,
                             temp_c=ts.mean_temp(t0, t1)))
            print(f"[{args.tag}] K={k:2d} T_a={ta:2d} ({period*1e3:.0f} ms): P_chunk={p_duty} mW  stalls={stalls}/{n}")
        del policy
        if args.device == "cuda":
            torch.cuda.empty_cache()

    ts.stop()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["run_id", "board", "tag", "engine", "device", "horizon", "cams", "cam_hw", "resize", "k", "ta",
              "run", "lat_med_ms", "lat_p99_ms", "p_mw", "n", "stalls", "temp_c", "power_source"]
    check_out_header(out, fields)
    new = not out.exists() or out.stat().st_size == 0
    with out.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"appended {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
