"""G7: does online success in LIBERO actually move with K?

P2 failed because the offline proxies were flat in K, so the quality half of the join could not
price the knob the controller turns. The simulation version of that failure is a ceiling effect:
a task so easy that every K succeeds. G7 is the gate that catches it before any controller work.

  pass  success rate is monotone in K and the 95% Wilson intervals at the endpoints do not overlap

Reports three things, because they fail differently:
  per-K success   Wilson interval, which is the right interval for a rate at small n (unlike the
                  normal approximation, it stays inside [0,1] and does not collapse at 0 or 1)
  paired McNemar  episodes share fixed init states across K, so the low-K/high-K comparison is
                  paired; the discordant pairs carry all the information and the unpaired test
                  throws most of it away
  latency         L(K) as measured, so the deadline T_a * 50 ms can be checked against it

  python analysis/libero_gate.py sim/results/libero_rollouts.csv
"""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

DT_MS = 1000.0 / 20.0   # LIBERO runs at 20 Hz, not the real rig's 30


def wilson(k, n, z=1.96):
    """95% Wilson score interval for k successes in n trials."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from the discordant counts b and c.

    b = succeeded at the high setting but not the low one, c = the reverse. Concordant pairs carry
    no information about a difference, so they are not in the test at all.
    """
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv", nargs="?", default="sim/results/libero_rollouts.csv")
    p.add_argument("--ta", type=int, help="only this T_a")
    p.add_argument("--suite")
    p.add_argument("--task-id", type=int)
    a = p.parse_args()

    rows = list(csv.DictReader(Path(a.csv).open()))
    for key, val in (("ta", a.ta), ("suite", a.suite), ("task_id", a.task_id)):
        if val is not None:
            rows = [r for r in rows if r[key] == str(val)]
    if not rows:
        raise SystemExit("no rows after filtering")

    tas = sorted({int(r["ta"]) for r in rows})
    print(f"{len(rows)} episodes  |  T_a present: {tas}")
    if len(tas) > 1 and a.ta is None:
        print("NOTE: several T_a in one file. G7 is a K sweep at fixed T_a; pass --ta.")

    by_k = defaultdict(list)
    for r in rows:
        by_k[int(r["k"])].append(r)

    print(f"\n{'K':>3} {'n':>4} {'succ':>6} {'rate':>7} {'95% Wilson':>18} "
          f"{'L_med':>8} {'deadline':>9} {'slack':>8}")
    rates = []
    for k in sorted(by_k):
        rs = by_k[k]
        n = len(rs)
        s = sum(int(r["success"]) for r in rs)
        lo, hi = wilson(s, n)
        rates.append((k, s, n, lo, hi))
        lats = [float(r["lat_med_ms"]) for r in rs if r["lat_med_ms"]]
        lmed = sorted(lats)[len(lats) // 2] if lats else float("nan")
        ta = int(rs[0]["ta"])
        dl = ta * DT_MS
        print(f"{k:>3} {n:>4} {s:>6} {s / n:>7.1%} {f'[{lo:.1%}, {hi:.1%}]':>18} "
              f"{lmed:>7.1f} {dl:>8.0f} {dl - lmed:>7.0f}")

    # Paired endpoint comparison: same init states, so pair on them.
    ks = sorted(by_k)
    if len(ks) >= 2:
        lo_k, hi_k = ks[0], ks[-1]
        low = {r["init_state"]: int(r["success"]) for r in by_k[lo_k]}
        high = {r["init_state"]: int(r["success"]) for r in by_k[hi_k]}
        shared = sorted(set(low) & set(high))
        b = sum(1 for i in shared if high[i] and not low[i])
        c = sum(1 for i in shared if low[i] and not high[i])
        print(f"\npaired K={lo_k} vs K={hi_k} on {len(shared)} shared init states")
        print(f"  K={hi_k} only: {b}   K={lo_k} only: {c}   "
              f"concordant: {len(shared) - b - c}   exact McNemar p = {mcnemar_exact(b, c):.4f}")
        if not shared:
            print("  (no shared init states -- rerun with the same --episodes at both K)")

    # Verdict
    print("\n=== G7 ===")
    if len(rates) < 2:
        print("INCONCLUSIVE: need at least two K values.")
        return
    (k0, _, _, lo0, hi0), (k1, _, _, lo1, hi1) = rates[0], rates[-1]
    # Either direction counts. For SmolVLA the published flow-step ablation has success FALLING
    # with K (80.5 / 74.0 / 66.0 / 65.5 at num_steps 1/2/4/10), which is still K pricing into
    # success -- it just means more compute is not more accuracy for this policy family.
    r = [x[1] / x[2] for x in rates]
    up = all(r[i] <= r[i + 1] + 1e-9 for i in range(len(r) - 1))
    down = all(r[i] >= r[i + 1] - 1e-9 for i in range(len(r) - 1))
    monotone = up or down
    direction = "rising" if up and not down else "falling" if down and not up else "flat"
    separated = hi0 < lo1 or hi1 < lo0
    print(f"  monotone in K:            {'yes (' + direction + ')' if monotone else 'no'}")
    print(f"  endpoints separated:      {'yes' if separated else 'no'} "
          f"(K={k0} [{lo0:.1%}, {hi0:.1%}] vs K={k1} [{lo1:.1%}, {hi1:.1%}])")
    if monotone and separated:
        print("  PASS -- K prices into online success. The quality half of the join is usable.")
    elif not separated and max(r[1] / r[2] for r in rates) > 0.9:
        print("  FAIL (ceiling) -- every K succeeds. Pick a harder task; do not tune the controller.")
    elif not separated and max(r[1] / r[2] for r in rates) < 0.1:
        print("  FAIL (floor) -- no K succeeds. Task is out of distribution or misconfigured.")
    else:
        print("  FAIL -- K does not separate. More episodes may help; check n against the interval width.")


if __name__ == "__main__":
    main()
