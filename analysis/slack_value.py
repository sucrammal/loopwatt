r"""What a latency budget is worth in watts, on the AGX, for SmolVLA.

THE QUESTION THIS ANSWERS. Aligning the async time base raised the tolerable inference delay from
~100 ms (naive indexing, d=2) to ~500 ms (aligned, d=10). Slack is not energy. It becomes energy
only if a cheaper power state exists inside the larger budget. This script prices that conversion
from `results/smolvla_feasibility.csv`, which measured SmolVLA latency AND module power on the same
AGX cells, so the exchange rate is measured rather than modelled.

WHAT IT COMPARES AGAINST. For each latency budget B it reports the minimum-energy power state whose
measured median latency is <= B. The reference is the SAME table at B=100 ms, i.e. what the naive
time base could have used. The delta between those two rows is what alignment bought.

THE METRIC. Energy per chunk, not watts:

    E_chunk = P_busy * L  +  P_idle * (T_chunk - L)

The idle term is the point. A chunk occupies T_a * dt of wall clock whatever the clock does, so a
state that halves busy power but doubles L does not halve energy -- it trades busy time for idle
time at a rate the idle rail decides. Quoting busy watts alone ranks states wrongly, and busy power
here is NOT monotone in clock (a slow clock stretches a memory-bound prefix, keeping the GPU
occupied longer at lower power), so the ranking has to be done on the product.

WHAT IT STRUCTURALLY CANNOT SEE. Three things.

  1. `AGX_MODULE` is an uncalibrated tegrastats rail, module only. No INA260, so G6 never cleared.
     Treat the watts as a consistent relative scale, not absolute truth.
  2. **One run per cell.** No replicates in this file. The AGX replicate floor measured elsewhere is
     0.024 W (median within-cell sd over 96 replicated cells), so any difference below ~0.05 W here
     is not resolved. The script prints that line itself rather than leaving it to the reader.
  3. It prices the SoC only. The arm draws roughly 4x the SoC on this task, and arm energy is
     governed by success rate, so a budget that buys watts while costing success is a net loss. That
     trade is priced in sim, not here.

RUN: python3 analysis/slack_value.py [results/smolvla_feasibility.csv]
"""

import csv
import sys

RAIL = "AGX_MODULE"          # module rail; see caveat 1
REPLICATE_FLOOR_W = 0.024    # median within-cell sd, 96 replicated AGX cells
T_CHUNK_MS = 500.0           # T_a=10 at LIBERO's 20 Hz. The chunk's wall-clock duration.
BUDGETS_MS = (100.0, 200.0, 300.0, 500.0)


def cells(path, k="1", cams="2"):
    """One row per (tag, dtype) at the K and camera count that matter.

    K=1 only: K is degenerate for this policy -- more flow steps buy sampling variance, not
    accuracy -- so every state worth costing runs at K=1. Both dtypes are kept because the
    TensorRT expert is a real, already-built option and it changes which state wins.
    """
    out = []
    for r in csv.DictReader(open(path)):
        if r["k"] != k or r["cams"] != cams or r["run"] == "prefix_only":
            continue
        lat = float(r["lat_med_ms"])
        busy = float(r[f"busy_{RAIL}_mW"]) / 1000.0
        idle = float(r[f"idle_{RAIL}_mW"]) / 1000.0
        # Energy over one chunk period, in joules. Stalling past the period is charged at busy
        # power for the overrun rather than silently ignored.
        active = min(lat, T_CHUNK_MS)
        e = (busy * active + idle * max(0.0, T_CHUNK_MS - lat)) / 1000.0
        if lat > T_CHUNK_MS:
            e += busy * (lat - T_CHUNK_MS) / 1000.0
        out.append(dict(tag=r["tag"], dtype=r["dtype"], lat=lat, busy=busy, idle=idle, e=e))
    return out


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "results/smolvla_feasibility.csv"
    rows = cells(path)
    if not rows:
        raise SystemExit(f"no K=1 two-camera cells in {path}")

    print(f"SmolVLA, K=1, 2 cameras, AGX {RAIL} rail, chunk period {T_CHUNK_MS:.0f} ms")
    print(f"energy per chunk = P_busy*L + P_idle*(T_chunk-L);  n=1 per cell, "
          f"replicate floor {REPLICATE_FLOOR_W:.3f} W\n")
    print(f"  {'budget':>7}  {'d@20Hz':>6}  {'state':<32} {'dtype':<16} "
          f"{'L ms':>7} {'P_busy W':>9} {'E/chunk J':>10}")
    best_at = {}
    for b in BUDGETS_MS:
        fit = [r for r in rows if r["lat"] <= b]
        if not fit:
            print(f"  {b:>6.0f}   {'-':>6}  (no state fits)")
            continue
        w = min(fit, key=lambda r: r["e"])
        best_at[b] = w
        d = int(-(-w["lat"] // 50))          # ceil(L / 50 ms)
        print(f"  {b:>6.0f}   {d:>6}  {w['tag']:<32} {w['dtype']:<16} "
              f"{w['lat']:>7.1f} {w['busy']:>9.2f} {w['e']:>10.4f}")

    lo, hi = BUDGETS_MS[0], BUDGETS_MS[-1]
    if lo in best_at and hi in best_at:
        a, z = best_at[lo], best_at[hi]
        de = a["e"] - z["e"]
        print(f"\n  what {hi:.0f} ms of slack buys over {lo:.0f} ms: "
              f"{de:+.4f} J/chunk ({100 * de / a['e']:+.1f}%), "
              f"mean power {de / (T_CHUNK_MS / 1000.0):+.3f} W")
        if abs(de / (T_CHUNK_MS / 1000.0)) < REPLICATE_FLOOR_W:
            print(f"  -> BELOW the {REPLICATE_FLOOR_W:.3f} W replicate floor: not resolved by this "
                  f"data. Needs replicates before it is quotable.")

    # Where the frontier stops improving. This is the number that decides whether slack is worth
    # anything at all: slack beyond the saturation latency has no buyer on this board.
    best = min(rows, key=lambda r: r["e"])
    print(f"\n  frontier saturates at L={best['lat']:.1f} ms ({best['tag']}, {best['dtype']}): "
          f"no slower state is cheaper, so slack past that is unspendable")
    idle_share = best["idle"] * (T_CHUNK_MS - best["lat"]) / 1000.0 / best["e"]
    print(f"  at that state the board is idle {T_CHUNK_MS - best['lat']:.0f} of {T_CHUNK_MS:.0f} ms "
          f"and idle is {100 * idle_share:.0f}% of chunk energy "
          f"(P_idle={best['idle']:.2f} W) -- the floor no latency knob reaches")

    # The frontier itself, so the reader can see whether the budget is even the binding thing.
    print("\n  full frontier (cheapest state at or under each measured latency):")
    seen = None
    for r in sorted(rows, key=lambda r: r["lat"]):
        run_best = min((x for x in rows if x["lat"] <= r["lat"]), key=lambda x: x["e"])
        if seen is not None and run_best["e"] >= seen - 1e-9:
            continue
        seen = run_best["e"]
        print(f"    L<={r['lat']:>6.1f} ms  ->  {run_best['tag']:<32} {run_best['dtype']:<16} "
              f"E={run_best['e']:.4f} J")


if __name__ == "__main__":
    main()
