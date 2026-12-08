r"""Grade the matched-pair staleness split: is a constant lag interchangeable with an open-loop ramp?

THE QUANTITY BOTH ARMS HOLD EQUAL. A cell (d, T_a) executes chunk indices d..d+T_a-1, so the average
executed action was planned `d + (T_a-1)/2` control steps before it ran. Call that the MEAN CHUNK
INDEX. It is the natural one-number summary of staleness, and the project has assumed it is a
sufficient statistic without ever testing that. Each pair below holds it equal and varies only the
SPLIT: a large d is a constant lag that withholds fresh observation from every action in the chunk,
while a large T_a is a ramp whose first action is nearly fresh and whose last is the stalest.

WHY PAIRED AND WHY ONE SEED. `episode_index` selects the initial state, so every cell in the run
sees the same 50 initial states and only the sampling noise is redrawn. That licenses exact McNemar
on the discordant episodes, which is far more powerful than comparing two independent rates at n=50
(where a 95% Wilson interval is ±14 points and almost nothing separates). The first chunk sweep
compared against a reference curve measured at other seeds AND interpolated between measured delay
points; both are removed here.

WHAT THIS STRUCTURALLY CANNOT SEE.
  1. One task, `libero_spatial[0]`, so this inherits B3. The second-task result showed the delay
     curve's knee moves between tasks, so the SPLIT effect may move too.
  2. Sampling noise only. A shared initial state is not a shared trajectory; the arms diverge
     immediately, so "paired" here means paired on the initial condition, not on the rollout.
  3. No energy. This grades accuracy. The energy composition lives in `analysis/chunk_sweep.py`,
     whose G-b is thin and should not be strengthened on the back of this script.

RUN: python3 analysis/staleness_split.py sim/results/staleness_split.csv
"""

import collections
import csv
import sys
from math import comb, sqrt

DT_MS = 50.0
CHUNK_SIZE = 50          # the checkpoint's own chunk_size; RTC needs d + T_a <= this.
# Prior measurements of (d=4, T_a=10) on this task, for the G-3 replicate check.
PRIOR_D4_TA10 = [(34, 50), (37, 50)]

# The four pairs, as (label, mean index, long-ramp arm, long-lag arm) with arms as (d, T_a).
PAIRS = [("A", 8.5, (4, 10), (6, 6)),
         ("B", 11.5, (2, 20), (7, 10)),
         ("C", 13.5, (4, 20), (9, 10)),
         ("D", 18.5, (4, 30), (9, 20))]


def mcnemar(a, b):
    """Exact two-sided paired test. a, b are {episode: 0|1}. Returns (p, a_only, b_only, n)."""
    eps = sorted(set(a) & set(b))
    ab = sum(1 for e in eps if a[e] and not b[e])
    ba = sum(1 for e in eps if b[e] and not a[e])
    n, k = ab + ba, min(ab, ba)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return p, ab, ba, len(eps)


def wilson(k, n, z=1.96):
    if not n:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def load(path):
    """(d, T_a) -> {episode: success}, aligned K=1 cells only."""
    out = collections.defaultdict(dict)
    for r in csv.DictReader(open(path)):
        if r["k"] != "1" or r["rtc"] != "guided":
            continue
        out[(int(r["d"]), int(r["ta"]))][int(r["episode"])] = int(r["success"])
    return dict(out)


def main(path):
    cells = load(path)
    if not cells:
        print(f"no aligned K=1 rows in {path}")
        return

    print("Matched-pair staleness split, libero_spatial[0], aligned time base, K=1\n")
    print(f"  {'d':>3} {'T_a':>4} {'mean idx':>9} {'period ms':>10} {'stalls':>7} "
          f"{'success':>10} {'rate':>6} {'95% Wilson':>16}")
    for (d, ta) in sorted(cells, key=lambda k: (k[0] + (k[1] - 1) / 2, k[0])):
        v = cells[(d, ta)]
        k, n = sum(v.values()), len(v)
        lo, hi = wilson(k, n)
        flag = " STALLS" if d > ta else ""
        if d + ta > CHUNK_SIZE:
            flag += " RTC-INVALID"
        print(f"  {d:>3} {ta:>4} {d + (ta - 1) / 2:>9.1f} {ta * DT_MS:>10.0f} "
              f"{max(0, d - ta):>7} {str(k) + '/' + str(n):>10} {100 * k / n:>5.0f}% "
              f"[{100 * lo:>5.1f},{100 * hi:>5.1f}]{flag}")

    # ---- G-1 -----------------------------------------------------------------------------------
    print("\n  G-1 STALENESS IS NOT ONE NUMBER -- at equal mean index, does the RAMP beat the LAG?")
    print("      (ramp = large T_a, small d; lag = large d, small T_a)\n")
    print(f"    {'pair':>4} {'mean idx':>9}  {'ramp (d,T_a)':<14} {'lag (d,T_a)':<14} "
          f"{'ramp':>7} {'lag':>7} {'discordant':>11} {'p':>8}")
    resolved, directions = 0, []
    for label, idx, ramp, lag in PAIRS:
        a, b = cells.get(ramp), cells.get(lag)
        if not (a and b):
            print(f"    {label:>4} {idx:>9.1f}  incomplete "
                  f"(ramp {'ok' if a else 'MISSING'}, lag {'ok' if b else 'MISSING'})")
            continue
        p, ab, ba, n = mcnemar(a, b)
        ra, rb = sum(a.values()) / len(a), sum(b.values()) / len(b)
        if p < 0.05:
            resolved += 1
            directions.append(ra > rb)
        mark = "  <- resolved" if p < 0.05 else ""
        print(f"    {label:>4} {idx:>9.1f}  {str(ramp):<14} {str(lag):<14} "
              f"{100 * ra:>6.0f}% {100 * rb:>6.0f}% {str(ab) + '-' + str(ba):>11} "
              f"{p:>8.4f}{mark}")
    if resolved >= 2 and all(directions):
        print(f"\n    -> G-1 PASS ({resolved} pairs resolved, all favouring the ramp). A constant lag "
              f"and an\n       open-loop ramp are NOT interchangeable at equal mean index. Mechanism "
              f"to report: d\n       withholds fresh observation from EVERY action in the chunk, "
              f"while the ramp's early\n       actions are nearly fresh -- so mean staleness is not "
              f"a sufficient statistic.")
    elif resolved >= 2:
        print(f"\n    -> G-1 AMBIGUOUS: {resolved} pairs resolved but they do not agree in direction "
              f"({directions}).\n       Report per-pair; do not claim a single mechanism.")
    else:
        print(f"\n    -> G-1 FAIL ({resolved} of {len(PAIRS)} pairs resolved). Mean staleness IS a "
              f"sufficient\n       statistic at this n, the first sweep's +26 points was seed noise "
              f"plus interpolation\n       against an unmeasured d=9, and the two knobs collapse to "
              f"one number. That is a CLEANER\n       result than the alternative -- report it, do "
              f"not re-run at another seed.")

    # ---- G-2 -----------------------------------------------------------------------------------
    print("\n  G-2 IS T_a FLAT ABOVE 5? d=4 at T_a=10 against T_a=40 (both stall-free, d<=T_a):")
    a, b = cells.get((4, 10)), cells.get((4, 40))
    if a and b:
        p, ab, ba, n = mcnemar(a, b)
        ra, rb = sum(a.values()) / len(a), sum(b.values()) / len(b)
        print(f"    T_a=10 {100 * ra:.0f}%  vs  T_a=40 {100 * rb:.0f}%   paired n={n}  "
              f"{ab}-{ba} discordant  p={p:.4f}")
        if p >= 0.05:
            print("    -> UNRESOLVED: success is flat in the horizon across 10..40, i.e. up to 2 s of\n"
                  "       open-loop execution is nearly free. The honest claim is about the HORIZON "
                  "being cheap,\n       not about a ramp beating a lag. Note this also makes G-1's "
                  "pairs low-contrast.")
        else:
            print(f"    -> RESOLVED and {'declining' if rb < ra else 'IMPROVING (investigate -- a longer horizon should not help)'}. "
                  f"The horizon has a real cost, so pair D\n       should show the largest gap in G-1.")
    else:
        print("    incomplete (need both (4,10) and (4,40))")

    # ---- G-3 -----------------------------------------------------------------------------------
    print("\n  G-3 REPLICATE -- (d=4, T_a=10) against its two prior measurements on this task:")
    v = cells.get((4, 10))
    if v:
        k, n = sum(v.values()), len(v)
        lo, hi = wilson(k, n)
        print(f"    this run: {k}/{n} = {100 * k / n:.0f}%  95% Wilson [{100 * lo:.1f}, {100 * hi:.1f}]")
        ok = True
        for pk, pn in PRIOR_D4_TA10:
            inside = lo <= pk / pn <= hi
            ok = ok and inside
            print(f"    prior {pk}/{pn} = {100 * pk / pn:.0f}%  "
                  f"{'inside' if inside else 'OUTSIDE the interval'}")
        print(f"    -> G-3 {'PASS' if ok else 'FAIL: seed variance exceeds what this design assumes, so every gate above is underpowered and n must rise before anything is claimed.'}")
    else:
        print("    (4,10) missing -- cannot grade")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sim/results/staleness_split.csv")
