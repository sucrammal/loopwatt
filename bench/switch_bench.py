"""Power-state switching overhead (P1.8, gate G3). Run on the Jetson. See docs/P1_guide.md Table C.

A runtime controller can only change the power state if the change fits in a chunk's spare time. For
every switch this measures three times, all from the instant the switch is requested:

  t_return_ms    the nvpmodel / devfreq write returns
  t_clock_ms     cur_freq reaches the new target
  t_stable_ms    inference latency settles at its new value (within --tol of the final median)

and, separately, what a switch fired in the middle of an inference does to that inference.

Three switch kinds:
  mode    nvpmodel -m <a> -> -m <b>, then pin the GPU to mode b's cap (what a controller would do)
  clock   devfreq min_freq/max_freq writes inside one mode, low <-> high
  inflight  a switch fired mid-inference; reports that inference's latency vs the baseline median

Needs a cached sudo timestamp: run `sudo -v` first.

Example:
  sudo -v
  python bench/switch_bench.py --reps 20 --engine tensorrt --engine-dir export/engines/dp_h64_r240x320
"""

import argparse
import csv
import re
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT))

from chunk_bench import build_policy, make_batch, one_chunk  # noqa: E402

GPU = next(Path("/sys/devices/platform/gpu.0/devfreq").glob("*"))
NVPMODEL_CONF = Path("/etc/nvpmodel.conf")


def sh(*cmd: str) -> str:
    return subprocess.run(cmd, capture_output=True, text=True).stdout


def sudo_write(path: Path, value: int):
    subprocess.run(["sudo", "-n", "tee", str(path)], input=f"{value}\n", capture_output=True, text=True)


def available() -> list[int]:
    return sorted(int(x) for x in (GPU / "available_frequencies").read_text().split())


def mode_caps() -> dict[int, tuple[str, int]]:
    """{mode id: (name, GPU cap in Hz)} from /etc/nvpmodel.conf. MAX_FREQ -1 means the highest step."""
    top = available()[-1]
    caps, cur = {}, None
    for line in NVPMODEL_CONF.read_text().splitlines():
        if m := re.match(r"< POWER_MODEL ID=(\d+) NAME=(\S+) >", line.strip()):
            cur = (int(m.group(1)), m.group(2))
            caps[cur[0]] = (cur[1], top)
        elif cur and (m := re.match(r"GPU MAX_FREQ (-?\d+)", line.strip())):
            caps[cur[0]] = (cur[1], top if int(m.group(1)) < 0 else int(m.group(1)))
    return caps


def cur_freq() -> int:
    return int((GPU / "cur_freq").read_text())


def pin(hz: int):
    sudo_write(GPU / "min_freq", available()[0])
    sudo_write(GPU / "max_freq", hz)
    sudo_write(GPU / "min_freq", hz)


def settle(policy, batch, device, seconds: float = 3.0) -> float:
    """Run inferences for `seconds` and return the median latency once settled."""
    lats = []
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        lats.append(one_chunk(policy, batch, device))
    return statistics.median(lats[len(lats) // 2 :])


def time_to_stable(policy, batch, device, t0: float, tol: float, max_s: float) -> tuple[float, float]:
    """Inference latencies after a switch at t0. Returns (t_stable_ms, final median L in ms).

    Stable = the first inference after which five in a row sit within `tol` of the final median.
    """
    stamps, lats = [], []
    while time.perf_counter() - t0 < max_s:
        lats.append(one_chunk(policy, batch, device))
        stamps.append(time.perf_counter())
    final = statistics.median(lats[-max(3, len(lats) // 4) :])
    for i in range(len(lats) - 4):
        if all(abs(x - final) <= tol * final for x in lats[i : i + 5]):
            return (stamps[i] - t0) * 1e3, final * 1e3
    return (stamps[-1] - t0) * 1e3, final * 1e3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--modes", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--k", type=int, default=4, help="small K keeps the latency probe fine-grained")
    p.add_argument("--engine", choices=["pytorch", "tensorrt"], default="pytorch")
    p.add_argument("--engine-dir")
    p.add_argument("--precision", default="fp16")
    p.add_argument("--tol", type=float, default=0.15, help="latency is 'stable' within this fraction")
    p.add_argument("--max-s", type=float, default=6.0, help="give up waiting for stability after this")
    p.add_argument("--kinds", nargs="+", default=["mode", "clock", "inflight"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--cams", type=int, default=2)
    p.add_argument("--cam-hw", type=int, nargs=2, default=[480, 640])
    p.add_argument("--resize", type=int, nargs=2, default=[240, 320])
    p.add_argument("--crop-ratio", type=float, default=0.9)
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--out", default="results/switch_overhead.csv")
    args = p.parse_args()
    if args.resize == [0, 0]:
        args.resize = None
    if subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode != 0:
        sys.exit("run 'sudo -v' first: this script needs a cached sudo timestamp")

    caps = mode_caps()
    policy = build_policy(args, args.k)
    if args.engine == "tensorrt":
        if not args.engine_dir:
            p.error("--engine tensorrt needs --engine-dir")
        from runtime.trt_dp import TRTDiffusionPolicy

        policy = TRTDiffusionPolicy(policy, args.engine_dir, args.precision)
    batch = make_batch(args)
    engine = "pytorch" if args.engine == "pytorch" else f"tensorrt_{args.precision}"
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    common = dict(run_id=run_id, engine=engine, k=args.k, horizon=args.horizon)
    rows = []

    def set_mode(m: int) -> bool:
        """Set mode m and pin its cap. Returns False if nvpmodel asked for a reboot."""
        out = subprocess.run(["sudo", "-n", "nvpmodel", "-m", str(m)], input="n\n",
                             capture_output=True, text=True)
        pin(caps[m][1])
        return "reboot" not in (out.stdout + out.stderr).lower()

    # 1. Mode switches: every ordered pair.
    if "mode" in args.kinds:
        for a in args.modes:
            for b in args.modes:
                if a == b:
                    continue
                for rep in range(args.reps):
                    set_mode(a)
                    settle(policy, batch, args.device, 2.0)
                    target = caps[b][1]
                    t0 = time.perf_counter()
                    out = subprocess.run(["sudo", "-n", "nvpmodel", "-m", str(b)], input="n\n",
                                         capture_output=True, text=True)
                    t_return = (time.perf_counter() - t0) * 1e3
                    pin(target)
                    while cur_freq() != target and time.perf_counter() - t0 < args.max_s:
                        time.sleep(0.002)
                    t_clock = (time.perf_counter() - t0) * 1e3
                    t_stable, lat = time_to_stable(policy, batch, args.device, t0, args.tol, args.max_s)
                    rows.append(dict(common, kind="mode", rep=rep,
                                     src=f"{caps[a][0]}_gpu{caps[a][1] // 10**6}",
                                     dst=f"{caps[b][0]}_gpu{target // 10**6}",
                                     t_return_ms=round(t_return, 1), t_clock_ms=round(t_clock, 1),
                                     t_stable_ms=round(t_stable, 1), lat_after_ms=round(lat, 2),
                                     reboot=int("reboot" in (out.stdout + out.stderr).lower())))
                print(f"mode {caps[a][0]} -> {caps[b][0]}: "
                      f"return {statistics.median(r['t_return_ms'] for r in rows[-args.reps:]):.0f} ms  "
                      f"clock {statistics.median(r['t_clock_ms'] for r in rows[-args.reps:]):.0f} ms  "
                      f"stable {statistics.median(r['t_stable_ms'] for r in rows[-args.reps:]):.0f} ms")

    # 2. Clock switches inside MAXN: lowest <-> highest, no nvpmodel call.
    if "clock" in args.kinds:
        set_mode(0)
        lo, hi = available()[0], caps[0][1]
        for a, b in ((lo, hi), (hi, lo)):
            for rep in range(args.reps):
                pin(a)
                settle(policy, batch, args.device, 2.0)
                t0 = time.perf_counter()
                pin(b)
                t_return = (time.perf_counter() - t0) * 1e3
                while cur_freq() != b and time.perf_counter() - t0 < args.max_s:
                    time.sleep(0.002)
                t_clock = (time.perf_counter() - t0) * 1e3
                t_stable, lat = time_to_stable(policy, batch, args.device, t0, args.tol, args.max_s)
                rows.append(dict(common, kind="clock", rep=rep, src=f"MAXN_gpu{a // 10**6}",
                                 dst=f"MAXN_gpu{b // 10**6}", t_return_ms=round(t_return, 1),
                                 t_clock_ms=round(t_clock, 1), t_stable_ms=round(t_stable, 1),
                                 lat_after_ms=round(lat, 2), reboot=0))
            print(f"clock {a // 10**6} -> {b // 10**6} MHz: "
                  f"return {statistics.median(r['t_return_ms'] for r in rows[-args.reps:]):.1f} ms  "
                  f"clock {statistics.median(r['t_clock_ms'] for r in rows[-args.reps:]):.0f} ms  "
                  f"stable {statistics.median(r['t_stable_ms'] for r in rows[-args.reps:]):.0f} ms")

    # 3. Switch fired in the middle of an inference: does that inference slow down?
    if "inflight" in args.kinds:
        set_mode(0)
        lo, hi = available()[0], caps[0][1]
        for name, a, b in (("clock_up", lo, hi), ("clock_down", hi, lo)):
            pin(a)
            base = settle(policy, batch, args.device, 3.0)
            for rep in range(args.reps):
                pin(a)
                settle(policy, batch, args.device, 1.0)
                fire = threading.Timer(base / 2, pin, args=(b,))
                fire.start()
                lat = one_chunk(policy, batch, args.device)
                fire.join()
                rows.append(dict(common, kind="inflight", rep=rep, src=f"MAXN_gpu{a // 10**6}",
                                 dst=f"MAXN_gpu{b // 10**6}", t_return_ms="", t_clock_ms="",
                                 t_stable_ms="", lat_after_ms=round(lat * 1e3, 2),
                                 lat_base_ms=round(base * 1e3, 2),
                                 slowdown_ms=round((lat - base) * 1e3, 2), reboot=0))
            med = statistics.median(r["slowdown_ms"] for r in rows[-args.reps:])
            print(f"inflight {name}: baseline {base * 1e3:.1f} ms, median change {med:+.1f} ms")

    pin(caps[0][1])
    if args.device == "cuda":
        torch.cuda.empty_cache()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["run_id", "engine", "k", "horizon", "kind", "rep", "src", "dst", "t_return_ms",
              "t_clock_ms", "t_stable_ms", "lat_after_ms", "lat_base_ms", "slowdown_ms", "reboot"]
    new = not out.exists()
    with out.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"\nappended {len(rows)} rows to {out}")
    print("G3: a switch is only allowed in a chunk where L + t_stable + sigma <= T_a * 33.3 ms")


if __name__ == "__main__":
    main()
