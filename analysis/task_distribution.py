r"""Grade B3: how much does DELAY TOLERANCE vary across LIBERO tasks, and is task 0 typical?

WHAT IS BEING MEASURED AND WHY IT IS THE SLOPE. `E_succ = (E_ok - E_fail) + E_fail/p`, so what a
power state costs is set by how much success it destroys, i.e. by the SLOPE of the success-vs-delay
curve, not by the success level. (CLAUDE.md retracts an earlier claim that the 1/p factor amplifies
a misranking near p=1; the relative cost of one lost point is U-shaped with a minimum near p=0.70,
so level is nearly irrelevant and slope is everything.) Slope here is points of success lost per
tick of added delay, d=4 -> d=8.

WHAT THIS CANNOT SEE. n=20 per cell, so one task's slope has a wide interval; the DISTRIBUTION over
ten tasks is the quantity, and G-3 reports how much of the spread is resolved rather than assumed.
One suite (libero_spatial), one seed, aligned time base, K=1, T_a=10.

RUN: python3 analysis/task_distribution.py sim/results/task_distribution.csv
"""

import collections
import csv
import statistics
import sys
from math import comb

D_LO, D_HI = 4, 8


def mcnemar(a, b):
    eps = sorted(set(a) & set(b))
    ab = sum(1 for e in eps if a[e] and not b[e])
    ba = sum(1 for e in eps if b[e] and not a[e])
    n, k = ab + ba, min(ab, ba)
    return (min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0), ab, ba


def main(path):
    cells = collections.defaultdict(dict)
    for r in csv.DictReader(open(path)):
        if r["k"] != "1" or r["ta"] != "10":
            continue
        cells[(int(r["task_id"]), int(r["d"]))][int(r["episode"])] = int(r["success"])

    tasks = sorted({t for t, _ in cells})
    print(f"Delay tolerance across {len(tasks)} libero_spatial tasks, d={D_LO} vs d={D_HI}, "
          f"paired initial states\n")
    print(f"  {'task':>4} {'p(d=4)':>8} {'p(d=8)':>8} {'lost pts':>9} {'pts/tick':>9} "
          f"{'discordant':>11} {'p':>8}")
    slopes, resolved = {}, 0
    for t in tasks:
        a, b = cells.get((t, D_LO)), cells.get((t, D_HI))
        if not (a and b):
            print(f"  {t:>4}  incomplete (d={D_LO} {'ok' if a else 'MISSING'}, "
                  f"d={D_HI} {'ok' if b else 'MISSING'})")
            continue
        ra, rb = sum(a.values()) / len(a), sum(b.values()) / len(b)
        pv, ab, ba = mcnemar(a, b)
        slope = 100 * (ra - rb) / (D_HI - D_LO)
        slopes[t] = slope
        if pv < 0.05:
            resolved += 1
        print(f"  {t:>4} {100 * ra:>7.0f}% {100 * rb:>7.0f}% {100 * (ra - rb):>8.0f} "
              f"{slope:>9.1f} {str(ab) + '-' + str(ba):>11} {pv:>8.4f}"
              f"{'  <-' if pv < 0.05 else ''}")

    if len(slopes) < 4:
        print(f"\n  only {len(slopes)} graded tasks; a distribution needs at least 4. Not graded.")
        return
    vals = sorted(slopes.values())
    q1, med, q3 = (statistics.quantiles(vals, n=4) if len(vals) >= 4 else (vals[0], vals[0], vals[-1]))

    print(f"\n  G-1 SPREAD of delay tolerance (points of success lost per tick):")
    print(f"      min {vals[0]:.1f}   Q1 {q1:.1f}   median {med:.1f}   Q3 {q3:.1f}   "
          f"max {vals[-1]:.1f}   IQR {q3 - q1:.1f}")
    if vals[0] > 0:
        print(f"      max/min ratio {vals[-1] / vals[0]:.1f}x "
              f"-- the two-task estimate was 8x (spatial ~12, object ~1.5 pts/tick)")
    else:
        neg = sum(1 for v in vals if v < 0)
        print(f"      no max/min ratio: {neg} of {len(vals)} tasks have a NEGATIVE slope (success "
              f"rose with delay),\n      which at n=20 means d=4 vs d=8 sits inside the noise band "
              f"for much of the suite.")

    print(f"\n  G-2 IS TASK 0 TYPICAL? its slope {slopes.get(0, float('nan')):.1f} against the "
          f"IQR [{q1:.1f}, {q3:.1f}]:")
    if 0 not in slopes:
        print("      task 0 missing -- cannot grade the gate that matters most")
    elif q1 <= slopes[0] <= q3:
        print(f"      -> G-2 PASS: task 0 sits in the interquartile range, so the project's "
              f"single-task\n         operating-point results generalise in the one way that "
              f"matters, and B3 narrows to a\n         caveat about success LEVEL rather than about "
              f"delay tolerance.")
    else:
        side = "STEEPER" if slopes[0] > q3 else "FLATTER"
        print(f"      -> G-2 FAIL: task 0 is {side} than three quarters of the suite. Every "
              f"operating-point\n         claim in this project is conditioned on an atypical task "
              f"and must say so in the same\n         sentence. Re-state the headline against the "
              f"MEDIAN task ({med:.1f} pts/tick), not task 0.")

    print(f"\n  G-3 HOW MUCH OF THE SPREAD IS REAL? {resolved} of {len(slopes)} tasks resolved at "
          f"p < 0.05.")
    if resolved < len(slopes) / 2:
        print(f"      Most tasks are unresolved at n=20, so the IQR above is an UPPER BOUND on the "
              f"true spread,\n      not an estimate of it. Do not quote the max/min ratio as a "
              f"measured range.")
    else:
        print(f"      A majority of tasks have a resolved delay cost, so the spread is mostly "
              f"signal.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sim/results/task_distribution.csv")
