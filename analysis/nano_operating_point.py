"""The Orin Nano's own operating point, computed the way the AGX's is.

Counterpart of analysis/operating_point.py. Same formula, same arm model, same success curve --
only L, P_busy and P_idle come from the Nano. Everything this prints is WITHIN-board.

WHAT CANNOT BE DONE HERE, AND WHY. The AGX reports AGX_MODULE; the Nano reports VDD_IN, which is
the whole module including the carrier board. They are different rails and are not comparable, so
this script will not print a cross-board watt ratio and neither should any write-up. The Nano also
carries CPU and GPU on a single rail (VDD_CPU_GPU_CV), so the busy-minus-idle delta cannot be
attributed to the GPU at all -- see docs/checkpoint_2026-12-01.md.

THREE THINGS IT REFUSES TO DO SILENTLY, because each one burned us already:
  1. Quote a cell whose replicates disagree by more than SCATTER_FLOOR_MS. rebekahwang is logged
     in on that board; contention would show up here and nowhere else.
  2. Quote a success rate at a d the sim never ran. success_rate() interpolates and is flat
     outside its range, so an unmeasured d returns a plausible number with no warning.
  3. Prefer the short-window power from the sweep when a steady-state measurement exists. Short
     windows catch the devfreq ramp; on the AGX that was a 28% error on idle.

RUN: sim/.venv/bin/python analysis/nano_operating_point.py
"""
import csv, sys, pathlib, statistics as st
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from e_succ_frontier import (E_ARM_OK_J, E_ARM_FAIL_J, STEPS_OK, STEPS_FAIL, SUCCESS,
                             SUCCESS_N, success_rate)

ROOT = pathlib.Path(__file__).resolve().parent.parent
GRID = ROOT / "results/smolvla_feasibility_nano.csv"
STEADY = ROOT / "results/rail_split_nano_steady.csv"
TA, HZ = 10, 20.0
RUN = "chunk_k1"                      # K=1 is the operating point on both boards
SCATTER_FLOOR_MS = 15.0               # replicate spread above this means the cell is contaminated
MEASURED_D = set(SUCCESS)


def cells(dtype):
    """(tag) -> latencies and powers across replicates, for one dtype."""
    out = {}
    if not GRID.exists():
        return out
    for r in csv.DictReader(open(GRID)):
        if r.get("run") != RUN or r.get("dtype") != dtype:
            continue
        out.setdefault(r["tag"], {"lat": [], "busy": [], "idle": [], "reps": set()})
        c = out[r["tag"]]
        c["lat"].append(float(r["lat_med_ms"]))
        c["busy"].append(float(r["busy_VDD_IN_mW"]) / 1000.0)
        if r.get("idle_VDD_IN_mW"):
            c["idle"].append(float(r["idle_VDD_IN_mW"]) / 1000.0)
        c["reps"].add(r.get("rep", "0"))
    return out


def steady():
    """tag -> (busy_W, idle_W, sd_W) from the steady-state rail sweep, if it has run.

    sd matters here in a way it does not on the AGX. The load is real SmolVLA inference, which
    has its own duty cycle inside the sampling window, so the busy mean carries a standard
    deviation around 1 W against a busy-minus-idle delta of 4-6 W. The AGX replicate floor is
    0.024 W. Any removable-energy figure from this board inherits that spread and must quote it.
    """
    out = {}
    if not STEADY.exists():
        return out
    for r in csv.DictReader(open(STEADY)):
        if r.get("rail") != "VDD_IN":
            continue
        out.setdefault(r["tag"], {})[r["phase"]] = (float(r["mean_mw"]) / 1000.0,
                                                    float(r["sd_mw"]) / 1000.0)
    return {k: (v["busy"][0], v["idle"][0], max(v["busy"][1], v["idle"][1]))
            for k, v in out.items() if {"busy", "idle"} <= set(v)}


def e_succ(L_ms, P_busy, P_idle):
    win_ms = TA * (1000.0 / HZ)
    d = int(-(-L_ms // (1000.0 / HZ)))
    p = success_rate(d)
    e_chunk = P_busy * L_ms / 1000.0 + P_idle * max(win_ms - L_ms, 0.0) / 1000.0
    c_ok, c_fail = -(-STEPS_OK // TA), -(-STEPS_FAIL // TA)
    soc = p * e_chunk * c_ok + (1 - p) * e_chunk * c_fail
    arm = p * E_ARM_OK_J + (1 - p) * E_ARM_FAIL_J
    removable = (P_busy - P_idle) * L_ms / 1000.0
    return dict(d=d, p=p, e_chunk=e_chunk, soc=soc, arm=arm, E=(soc + arm) / p,
                duty=L_ms / win_ms, removable=removable,
                removable_pct=100.0 * removable / e_chunk if e_chunk else 0.0)


def main():
    sd = steady()
    print(f"\nORIN NANO OPERATING POINT   K=1, T_a={TA}, {HZ:.0f} Hz, 2 cameras")
    print(f"  power rail VDD_IN (whole module). NOT comparable to the AGX's AGX_MODULE.")
    print(f"  steady-state rail data: {'YES' if sd else 'NO -- power below is short-window, see header'}\n")

    any_rows = False
    for dtype in ("native", "trt_fp16_expert"):
        cs = cells(dtype)
        if not cs:
            continue
        any_rows = True
        print(f"  --- dtype={dtype} ---")
        print(f"  {'state':26s} {'reps':>4s} {'L ms':>8s} {'spread':>7s} {'d':>3s} {'succ':>6s} "
              f"{'E_succ J':>9s}  flags")
        rank = []
        for tag in sorted(cs, key=lambda t: st.median(cs[t]["lat"])):
            c = cs[tag]
            L = st.median(c["lat"])
            spread = max(c["lat"]) - min(c["lat"])
            flags = []
            if spread > SCATTER_FLOOR_MS:
                flags.append(f"SCATTER {spread:.0f}ms -- do not quote")
            sd_w = None
            if tag in sd:
                P_busy, P_idle, sd_w = sd[tag]
            else:
                P_busy = st.median(c["busy"])
                P_idle = st.median(c["idle"]) if c["idle"] else float("nan")
                flags.append("short-window power")
            r = e_succ(L, P_busy, P_idle)
            r['sd_w'], r['L_ms'] = sd_w, L
            if r["d"] not in MEASURED_D:
                flags.append(f"d={r['d']} INTERPOLATED, never ran in sim")
            print(f"  {tag:26s} {len(c['reps']):>4d} {L:8.1f} {spread:7.1f} {r['d']:3d} "
                  f"{100*r['p']:5.1f}% {r['E']:9.1f}  {'; '.join(flags) or 'ok'}")
            if not flags:
                rank.append((r["E"], tag, r))
        if rank:
            E, tag, r = min(rank)
            print(f"\n  QUOTABLE OPTIMUM  {tag}")
            print(f"    L {r['d']*50:.0f} ms bucket, duty {100*r['duty']:.1f}%, "
                  f"e_chunk {r['e_chunk']:.3f} J, removable {r['removable']:.3f} J "
                  f"({r['removable_pct']:.1f}% of SoC energy)")
            if r.get("sd_w"):
                # removable = (P_busy - P_idle) * L, so the rail sd propagates straight into it
                err = r["sd_w"] * 2 ** 0.5 * (r["L_ms"] / 1000.0)
                lo = 100.0 * (r["removable"] - err) / r["e_chunk"]
                hi = 100.0 * (r["removable"] + err) / r["e_chunk"]
                print(f"    rail sd {r['sd_w']:.2f} W -> removable is {lo:.0f}-{hi:.0f}% of SoC "
                      f"energy, NOT {r['removable_pct']:.1f}% to one decimal")
            print(f"    E_succ {r['E']:.0f} J = SoC {r['soc']:.1f} + arm {r['arm']:.1f}, over p={r['p']:.2f}")
            print(f"    arm share {100*r['arm']/(r['soc']+r['arm']):.1f}% (MODELLED)")
        else:
            print(f"\n  NO QUOTABLE CELL for dtype={dtype}: every state carries a flag above.")
        print()

    if not any_rows:
        print("  no rows yet -- the sweep has not produced results/smolvla_feasibility_nano.csv")
        return
    print("  Measured d in the sim: " + ", ".join(str(d) for d in sorted(MEASURED_D)))
    print("  Any d outside that set is interpolated by success_rate() with no warning of its own.")


if __name__ == "__main__":
    main()
