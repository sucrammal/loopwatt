r"""The last knob: does the RTC guidance SCHEDULE matter, and does its optimum move with delay?

WHY THIS KNOB. `sim/run_k_rtc_control.sh` measured that turning guidance off costs 28 points at K=1
(40% -> 68%, 6-20 paired, p=0.0094) while adding 5 ms of latency (304.3 -> 309.7 ms). That makes
RTC the only knob in this project with a large demonstrated range AND no meaningful latency cost:
K costs 2.1x latency and returns nothing, sparsity and quantization are cliffs that save no energy
on this hardware, and the whole power table spans 2.1x in busy watts.

WHY IT WAS NEVER TESTED. Across every CSV: rtc_sched is ZEROS in 3166 rows, LINEAR in 70, EXP in 10
and ONES in NONE -- and every LINEAR/EXP cell ran at d=7, 14 or 20, where ZEROS also scores 0/10 to
0/20. The off-default weights (3.0, 30.0) are likewise d>=7, n=10. The comparison has only ever been
made where the policy fails whatever you do.

WHAT THE SCHEDULE IS. Inference takes time, so when a chunk is ready the arm has already executed d
actions of the previous one. RTC generates the new chunk as inpainting, holding those d fixed. The
schedule sets how the guidance weight falls off PAST them: ZEROS pins only the committed actions,
ONES pins everything to the horizon, LINEAR decays between.

WHY H1 COULD LIVE HERE, mechanically. The count of pinned actions IS d. At d=2 two of a 20-step
horizon are pinned; at d=4, four. How much of the chunk the schedule should hold is therefore a
function of d by construction, so the optimal schedule has a real reason to MOVE with the delay --
which is H1's claim, in a knob that costs nothing to switch.

WHAT THIS CANNOT SEE. One task, one horizon, one guidance weight (10.0, the default). It tests the
SHAPE of the falloff, not its magnitude; if a schedule wins, weight is the follow-up. It also cannot
separate "this schedule is better" from "this schedule happens to suit T_a=20", since the horizon is
fixed.

RUN: python3 analysis/rtc_schedule.py
"""

import collections
import csv
import statistics
import sys

sys.path.insert(0, "analysis")
from stats import mcnemar, wilson   # noqa: E402

BAND = 14.0   # Wilson half-width at n=50, this project's measured resolution floor
REF = "ZEROS"


def main(path="sim/results/rtc_schedule.csv"):
    cells, lat = collections.defaultdict(dict), collections.defaultdict(list)
    try:
        rows = list(csv.DictReader(open(path)))
    except OSError:
        print(f"not yet run: {path}")
        return
    for r in rows:
        try:
            k = (int(r["d"]), r["rtc_sched"])
            cells[k][int(r["episode"])] = int(r["success"])
            lat[k].append(float(r["lat_med_ms"]))
        except (KeyError, ValueError):
            continue
    if not cells:
        print("no usable rows")
        return
    ds = sorted({d for d, _ in cells})
    scheds = sorted({s for _, s in cells}, key=lambda s: (s != REF, s))

    print("libero_spatial[0], K=1, T_a=20, guidance weight 10.0, n=50 paired on shared states\n")
    print(f"  {'d':>3} {'schedule':<9} {'success':>10} {'rate':>7} {'95% Wilson':>15} {'L_med':>9}"
          f"  vs {REF}")
    best = {}
    for d in ds:
        for s in scheds:
            v = cells.get((d, s))
            if not v:
                continue
            k, n = sum(v.values()), len(v)
            lo, hi = wilson(k, n)
            tail = ""
            if s != REF and (d, REF) in cells:
                p, ab, ba, m = mcnemar(cells[(d, REF)], v)
                delta = 100 * k / n - 100 * sum(cells[(d, REF)].values()) / len(cells[(d, REF)])
                tail = (f"{delta:+6.1f} pts  {ab}-{ba} p={p:.4f}"
                        + ("  <- RESOLVED" if p < 0.05 else ""))
            print(f"  {d:>3} {s:<9} {f'{k}/{n}':>10} {100 * k / n:>6.0f}% "
                  f"[{100 * lo:>5.0f},{100 * hi:>5.0f}] {statistics.mean(lat[(d, s)]):>8.1f}ms  {tail}")
            if d not in best or k / n > best[d][1]:
                best[d] = (s, k / n)
        print()

    # ---- G-1 -------------------------------------------------------------------------------
    print(f"  G-1 IS {REF} THE RIGHT DEFAULT? any schedule beating it by a RESOLVED margin is a")
    print("      free accuracy win, since the schedule costs no latency.")
    wins = []
    for d in ds:
        for s in scheds:
            if s == REF or (d, s) not in cells or (d, REF) not in cells:
                continue
            p, ab, ba, _ = mcnemar(cells[(d, REF)], cells[(d, s)])
            delta = (100 * sum(cells[(d, s)].values()) / len(cells[(d, s)])
                     - 100 * sum(cells[(d, REF)].values()) / len(cells[(d, REF)]))
            if delta > 0 and p < 0.05:
                wins.append((d, s, delta, p))
    if wins:
        for d, s, delta, p in wins:
            print(f"      -> G-1 PASS: {s} beats {REF} at d={d} by {delta:+.1f} pts, p={p:.4f}.")
        print("         A free accuracy win on a knob with no latency cost. Change the default.")
    else:
        print(f"      -> G-1 FAIL: no schedule resolves better than {REF} at any delay tested.")
        print(f"         {REF} is vindicated as the default -- previously it was the default by")
        print("         inheritance, never by test, so this converts an assumption into a result.")

    # ---- G-2 -------------------------------------------------------------------------------
    print("\n  G-2 DOES THE OPTIMUM MOVE WITH d? (H1's claim, in the one knob that is free)")
    for d in ds:
        if d in best:
            print(f"      d={d}: best is {best[d][0]} at {100 * best[d][1]:.0f}%")
    uniq = {v[0] for v in best.values()}
    if len(uniq) > 1 and wins:
        print("      -> G-2 PASS: a different schedule wins at different delays AND at least one")
        print("         contrast resolves. That is H1's coupling, measured, on a knob with a")
        print("         28-point range and ~5 ms of cost -- the first support H1 has on any axis.")
    elif len(uniq) > 1:
        print("      -> G-2 WEAK: the argmax moves but no contrast resolves. At n=50 an argmax that")
        print("         moves inside the noise band is not evidence of coupling; it is what noise")
        print("         looks like. Report as unresolved, and do NOT call it H1 support.")
    else:
        print(f"      -> G-2 FAIL: {list(uniq)[0]} wins at every delay tested, so the optimum does")
        print("         not move. H1 stays unsupported and the schedule is a STATIC setting.")

    # ---- G-3 -------------------------------------------------------------------------------
    print("\n  G-3 SANITY: the schedule must not buy accuracy with TIME.")
    for d in ds:
        ls = {s: statistics.mean(lat[(d, s)]) for s in scheds if (d, s) in lat}
        if len(ls) < 2:
            continue
        spread = max(ls.values()) - min(ls.values())
        print(f"      d={d}: L_med spread {spread:.1f} ms across {len(ls)} schedules "
              f"({', '.join(f'{s} {v:.0f}' for s, v in ls.items())})")
        if spread > 20:
            print("         -> G-3 FAIL: the schedules differ in latency by more than 20 ms, so any")
            print("            win must be priced in E_succ rather than treated as free.")
        else:
            print("         -> G-3 PASS: within 20 ms, so a schedule win is genuinely free.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sim/results/rtc_schedule.csv")
