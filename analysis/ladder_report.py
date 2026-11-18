"""Conditional pass rates from an ordinal-ladder trial block.

A binary success rate at n=20 has a +/-17 point interval and says nothing. The ladder's
point is that it localises the loss: the same 20 trials give a pass rate for each
transition, and those are what tell you where to spend effort.

Usage: python analysis/ladder_report.py [results/ladder_trials_v2.csv]
"""
import csv
import sys
from math import sqrt

RUNGS = ["reached_block", "grasped", "lifted", "over_slot",
         "contacted", "inserted", "released", "retreated"]


def wilson(k, n, z=1.96):
    """Wilson score interval: honest at small n, unlike the normal approximation."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * max(0.0, c - h), 100 * min(1.0, c + h)


def main(path="results/ladder_trials_v2.csv"):
    rows = [r for r in csv.DictReader(l for l in open(path) if not l.startswith("#"))]
    reached = {r["highest_rung"]: int(r["count"]) for r in rows}
    n = int(rows[0]["n_trials"])

    # How many trials got AT LEAST to each rung: everything that stopped at or above it.
    idx = {r: i for i, r in enumerate(RUNGS)}
    at_least = [sum(c for rung, c in reached.items() if idx[rung] >= i) for i in range(len(RUNGS))]

    print(f"=== highest rung reached (n={n}) ===")
    for rung in RUNGS:
        if rung in reached:
            print(f"  {rung:14} {reached[rung]:2d}  {100*reached[rung]/n:3.0f}%")

    print("\n=== conditional pass rate per transition (95% Wilson) ===")
    steps = []
    for i in range(len(RUNGS) - 1):
        m, k = at_least[i], at_least[i + 1]
        if m == 0:
            continue
        lo, hi = wilson(k, m)
        steps.append((RUNGS[i], RUNGS[i + 1], k, m))
        print(f"  {RUNGS[i]:14} -> {RUNGS[i+1]:14} {k:2d}/{m:<2d} = {100*k/m:3.0f}%   [{lo:3.0f}%, {hi:3.0f}%]")

    overall = at_least[-1] / n
    print(f"\n=== overall {at_least[-1]}/{n} = {100*overall:.0f}%  "
          f"[{wilson(at_least[-1], n)[0]:.0f}%, {wilson(at_least[-1], n)[1]:.0f}%] ===")
    print("\n=== lift from fixing one transition to 100% ===")
    for a, b, k, m in steps:
        if k == m:
            continue
        alt = overall / (k / m)
        print(f"  {a:14} -> {b:14} {100*alt:3.0f}%  ({100*(alt-overall):+.0f} pts)")


if __name__ == "__main__":
    main(*sys.argv[1:])
