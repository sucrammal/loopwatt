r"""Per-rail idle vs busy power on the AGX. Which compute knob can still win anything?

WHY THIS IS THE FIRST MEASUREMENT AND NOT THE FIFTH. Every hardware knob in the knob doc is a bet
about which rail carries the watts, and that split has never been measured -- the project has only
ever logged the module total or `VDD_IN`. The split decides the ordering:

  * If the CPU rail is a small share of idle, then CPU clock, CPU governor and cores-online are all
    competing for that share and cannot pay, however well they work.
  * If the 5V0 carrier rail dominates idle, the winning knobs are the ones that cut board-level
    draw (headless boot, stopping services, peripherals), not the ones that cut compute.
  * Only the rails whose BUSY-minus-IDLE delta is large are reachable by a frequency knob at all.

And the metric that matters is energy per success, where the SoC is only ~28% of a successful
attempt (`analysis/e_succ_frontier.py`), so a knob has to clear a high bar before it is worth any
latency. A knob that cannot even reach a big rail is not worth measuring further.

WHAT IT COMPARES AGAINST. Idle means this board with no policy running: the floor you pay for
existing. Busy means the same board under `--load-cmd`. The delta is what the workload adds, and it
is the only part a compute knob can touch. Both are reported per rail, with the sample standard
deviation beside them, because the AGX replicate floor is 0.024 W and a delta smaller than the
scatter is not a finding.

WHAT IT STRUCTURALLY CANNOT SEE. `tegrastats` reads the INA3221 shunts and is uncalibrated -- G6
never cleared, there is no INA260 reference -- so these are a consistent relative scale, not
absolute watts. It also samples at coarse intervals, so a short burst inside an otherwise idle
window is averaged away; that is the right behaviour for an energy question and the wrong one for a
peak-power question.

SAFETY. This script is READ-ONLY with respect to board state: it changes no clock, no power mode and
no EMC rate, so it is safe on the borrowed AGX and needs no sudo (`tegrastats` and the INA3221
hwmon nodes are readable by a plain user). It deliberately does NOT take /tmp/lw_gpu.lock, because
the load command it launches takes the lock itself; taking it here would deadlock against the child.

RUN (on the board):
    ~/lw310/bin/python bench/rail_split.py --idle-s 20 --out results/rail_split.csv
    ~/lw310/bin/python bench/rail_split.py --load-cmd "..." --tag MAXN_gpu408
"""

import argparse
import csv
import re
import shutil
import statistics
import subprocess
import threading
import time
from pathlib import Path

RAIL_RE = re.compile(r"(VDD[A-Z0-9_]*|VIN[A-Z0-9_]*)\s+(\d+)mW/(\d+)mW")
TEMP_RE = re.compile(r"tj@([\d.]+)C")
# The 0x41 chip's rail is omitted from chunk_bench's AGX_MODULE sum but tegrastats prints it, and
# the knob doc asks for it explicitly, so it is captured here and reported separately rather than
# folded into a total that earlier rows would not match.
MODULE_RAILS = ("VDD_GPU_SOC", "VDD_CPU_CV", "VIN_SYS_5V0")

FIELDS = ["ts", "board", "tag", "phase", "rail", "mean_mw", "sd_mw", "n", "share_pct",
          "delta_mw", "gpu_hz", "emc_live_mhz", "pmode", "temp_c", "load_cmd", "note"]


class Sampler:
    """tegrastats in a background thread. Samples are (t, {rail: mW}, tj_c)."""

    def __init__(self, interval_ms=500):
        if not shutil.which("tegrastats"):
            raise SystemExit("tegrastats not found: this script only runs on a Jetson")
        self.interval_ms = interval_ms
        self.samples = []
        self._proc = None

    def __enter__(self):
        self._proc = subprocess.Popen(["tegrastats", "--interval", str(self.interval_ms)],
                                      stdout=subprocess.PIPE, text=True)
        threading.Thread(target=self._read, daemon=True).start()
        return self

    def _read(self):
        for line in self._proc.stdout:
            rails = {n: int(cur) for n, cur, _avg in RAIL_RE.findall(line)}
            if all(r in rails for r in MODULE_RAILS):
                rails["AGX_MODULE"] = sum(rails[r] for r in MODULE_RAILS)
            t = TEMP_RE.search(line)
            if rails:
                self.samples.append((time.perf_counter(), rails,
                                     float(t.group(1)) if t else None))

    def __exit__(self, *_):
        if self._proc:
            self._proc.terminate()
            self._proc.wait()

    def window(self, t0, t1):
        """Per-rail (mean mW, sd mW, n) over [t0, t1], plus mean tj."""
        rows = [(r, c) for t, r, c in self.samples if t0 <= t <= t1]
        out = {}
        for rail in {k for r, _ in rows for k in r}:
            v = [r[rail] for r, _ in rows if rail in r]
            if v:
                out[rail] = (statistics.fmean(v),
                             statistics.stdev(v) if len(v) > 1 else 0.0, len(v))
        temps = [c for _, c in rows if c is not None]
        return out, (statistics.fmean(temps) if temps else None)


def read(path, scale=1.0, fmt="{:.0f}"):
    """Board state, best effort. A node that is absent or unreadable is reported as such rather
    than silently defaulting -- a missing readback is exactly how the mislabelled EMC runs got
    into the results."""
    try:
        return fmt.format(int(Path(path).read_text().strip()) / scale)
    except Exception as e:
        return f"unreadable({type(e).__name__})"


def provenance():
    gpu = read("/sys/devices/platform/17000000.gpu/devfreq/17000000.gpu/cur_freq", 1e6)
    emc = read("/sys/kernel/debug/clk/emc/clk_rate", 1e6)   # the LIVE rate; bpmp/rate is the max
    try:
        pmode = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True,
                               timeout=10).stdout.split("\n")
        pmode = next((l.strip() for l in pmode if l.strip() and "Power Mode" not in l), "?")
    except Exception as e:
        pmode = f"unreadable({type(e).__name__})"
    return gpu, emc, pmode


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--idle-s", type=float, default=20.0,
                   help="seconds of idle to average. The floor is the dominant term, so measure "
                        "it for at least as long as the load.")
    p.add_argument("--settle-s", type=float, default=5.0,
                   help="discarded at the start of each phase; the governor ramps and tegrastats' "
                        "first lines carry the previous state")
    p.add_argument("--load-cmd", default="",
                   help="shell command for the busy phase. It must take /tmp/lw_gpu.lock itself. "
                        "Empty = measure the idle floor only.")
    p.add_argument("--busy-s", type=float, default=20.0,
                   help="seconds of the load's TAIL to average, so a model-load warmup at the "
                        "head is excluded")
    p.add_argument("--board", default="agx_orin", choices=["agx_orin", "orin_nano"])
    p.add_argument("--tag", default="", help="power-state tag, e.g. MAXN_gpu408. Defaults to the "
                                             "mode and clock read off the board.")
    p.add_argument("--interval-ms", type=int, default=500)
    p.add_argument("--out", default="results/rail_split.csv")
    p.add_argument("--note", default="")
    a = p.parse_args()

    gpu_hz, emc, pmode = provenance()
    tag = a.tag or f"{pmode.split()[0] if pmode.split() else '?'}_gpu{gpu_hz}"
    print(f"board={a.board}  mode={pmode}  gpu={gpu_hz} MHz  emc_live={emc} MHz  tag={tag}")
    if a.load_cmd:
        print(f"load: {a.load_cmd}")

    with Sampler(a.interval_ms) as s:
        print(f"idle for {a.idle_s:.0f}s (first {a.settle_s:.0f}s discarded) ...")
        t0 = time.perf_counter()
        time.sleep(a.idle_s)
        idle, idle_t = s.window(t0 + a.settle_s, time.perf_counter())

        busy, busy_t, rc = {}, None, None
        if a.load_cmd:
            print("load running ...")
            t1 = time.perf_counter()
            rc = subprocess.run(a.load_cmd, shell=True).returncode
            t2 = time.perf_counter()
            if t2 - t1 < a.settle_s + 2:
                print(f"WARNING: load ran {t2 - t1:.1f}s, shorter than settle+2s. The busy window "
                      f"is too thin to average; raise the load's duration.")
            # Average the TAIL of the load, not the head. The load command loads a model to the
            # GPU first, which draws power but is not the workload; a head-anchored window would
            # average that in and under-report busy draw. The tail is steady-state inference.
            tail = min(t2 - t1 - a.settle_s, a.busy_s)
            busy, busy_t = s.window(t2 - max(tail, 1.0), t2)
            print(f"load exited rc={rc} after {t2 - t1:.1f}s")

    total_idle = idle.get("AGX_MODULE", (0,))[0] or sum(v[0] for v in idle.values())
    gpu_hz2, emc2, _ = provenance()
    if (gpu_hz2, emc2) != (gpu_hz, emc):
        print(f"NOTE: board state moved during the run (gpu {gpu_hz}->{gpu_hz2} MHz, "
              f"emc {emc}->{emc2} MHz). EMC at idle sits at its minimum whatever the cap, so a "
              f"change here is expected under load and is not a failed cap.")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with out.open("a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        print(f"\n  {'rail':<18} {'idle mW':>10} {'sd':>7} {'busy mW':>10} {'sd':>7} "
              f"{'delta mW':>9} {'% of idle':>9}")
        for rail in sorted(idle, key=lambda r: -idle[r][0]):
            im, isd, n = idle[rail]
            bm, bsd, bn = busy.get(rail, (None, None, 0))
            delta = None if bm is None else bm - im
            share = 100 * im / total_idle if total_idle and rail != "AGX_MODULE" else None
            print(f"  {rail:<18} {im:>10.0f} {isd:>7.1f} "
                  f"{'' if bm is None else f'{bm:>10.0f}'} {'' if bsd is None else f'{bsd:>7.1f}'} "
                  f"{'' if delta is None else f'{delta:>9.0f}'} "
                  f"{'' if share is None else f'{share:>8.1f}%'}")
            phases = [("idle", im, isd, n)]
            if bm is not None:
                phases.append(("busy", bm, bsd, bn))
            for phase, m, sd, nn in phases:
                w.writerow(dict(ts=time.strftime("%Y%m%d_%H%M%S"), board=a.board, tag=tag,
                                phase=phase, rail=rail, mean_mw=round(m, 1), sd_mw=round(sd, 1),
                                n=nn, share_pct="" if share is None else round(share, 2),
                                delta_mw="" if delta is None else round(delta, 1),
                                gpu_hz=gpu_hz, emc_live_mhz=emc, pmode=pmode,
                                temp_c=(busy_t if phase == "busy" else idle_t),
                                load_cmd=a.load_cmd, note=a.note))
    print(f"\n  -> {out}")
    if busy:
        # The line that decides the knob ordering, stated so nobody has to recompute it.
        reach = {r: busy[r][0] - idle[r][0] for r in busy if r in idle and r != "AGX_MODULE"}
        big = max(reach, key=reach.get)
        print(f"  the workload adds {reach[big]:.0f} mW on {big} and "
              f"{sum(reach.values()) - reach[big]:.0f} mW across every other rail combined.")
        print(f"  idle is {total_idle:.0f} mW, so a knob that removed ALL of the workload's draw "
              f"would leave {100 * total_idle / (total_idle + sum(reach.values())):.0f}% of busy "
              f"power standing.")


if __name__ == "__main__":
    main()
