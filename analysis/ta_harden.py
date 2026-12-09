r"""Harden the project's headline: is T_a=20 really better than T_a=10, at n=100 across two seeds?

WHY THIS RUN EXISTS. Static T_a=20 beats T_a=10 on BOTH axes at once -- 62% -> 80% success and
0.5005 -> 0.4409 J per control step, i.e. -41.4% of `E_succ`. It is the largest result the project
has and the only knob that is not a cliff. But the accuracy half rested on ONE paired contrast at
seed 5000 with **p=0.0490** -- a single discordant episode from not resolving. A -41% headline at
p=0.049 does not survive review; the same headline at n=100 does.

WHY THIS IS CHEAP. The horizon sweep's `none` cell is already static T_a=20 at seed 9500 over 50
initial states, so only the T_a=10 arm at that seed was missing. One 50-episode run buys a second
INDEPENDENT paired contrast, not merely more episodes of the first.

HOW TWO SEEDS ARE COMBINED. Each seed is its own set of paired episodes over its own 50 initial
states, so the discordant counts from the two are independent and pool directly into one exact
binomial test. This is NOT the same as pretending there are 100 shared initial states -- the
pairing lives inside each seed, and pooling only the discordants is what respects that.

WHAT THIS STRUCTURALLY CANNOT SEE. One task (`libero_spatial[0]`, so B3 applies) at one delay
(d=4). It tests T_a=10 vs 20 only; 20 vs 30 vs 40 was unresolved at seed 5000 (p=0.1796) and is not
re-tested here, so "20 is the optimum" still means "resolved better than 10, and indistinguishable
from larger horizons while scoring highest", not "resolved better than everything".

RUN: python3 analysis/ta_harden.py
"""

import csv
import sys
from math import comb

sys.path.insert(0, "analysis")
from stats import mcnemar, wilson   # noqa: E402

DT = 50.0


def load(path, want_ta, want_d=4, key=None):
    """{episode: success} for the one cell matching this horizon and delay."""
    out = {}
    for r in csv.DictReader(open(path)):
        if r["k"] != "1" or r["rtc"] != "guided":
            continue
        if int(r["d"]) != want_d:
            continue
        ta = int(r["ta_lo"]) if r.get("ta_lo") else int(r["ta"])
        if ta != want_ta:
            continue
        if key and not key(r):
            continue
        out[int(r["episode"])] = int(r["success"])
    return out


def exact(ab, ba):
    n, k = ab + ba, min(ab, ba)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def main():
    arms = {
        5000: (load("sim/results/staleness_split.csv", 10),
               load("sim/results/staleness_split.csv", 20)),
        9500: (load("sim/results/ta_harden.csv", 10),
               load("sim/results/phase_horizon.csv", 20,
                    key=lambda r: r.get("phase_ta_hi") == "none")),
    }
    print("T_a=10 vs T_a=20 at d=4, libero_spatial[0], paired within each seed\n")
    print(f"  {'seed':>6} {'T_a=10':>12} {'T_a=20':>12} {'discordant':>11} {'p':>8}")
    tot_ab = tot_ba = 0
    for seed, (a, b) in arms.items():
        if not a or not b:
            print(f"  {seed:>6}   incomplete (T_a=10 {'ok' if a else 'MISSING'}, "
                  f"T_a=20 {'ok' if b else 'MISSING'})")
            continue
        p, ab, ba, n = mcnemar(a, b)
        tot_ab += ab
        tot_ba += ba
        ka, kb = sum(a.values()), sum(b.values())
        print(f"  {seed:>6} {f'{ka}/{len(a)} ({100 * ka / len(a):.0f}%)':>12} "
              f"{f'{kb}/{len(b)} ({100 * kb / len(b):.0f}%)':>12} "
              f"{f'{ab}-{ba}':>11} {p:>8.4f}{'  <- resolved' if p < 0.05 else '  unresolved'}")

    print("\n  G-1 DOES IT REPLICATE INDEPENDENTLY? seed 9500 is a fresh set of 50 initial states.")
    if len(arms) == 2 and all(a and b for a, b in arms.values()):
        a, b = arms[9500]
        p9, ab9, ba9, _ = mcnemar(a, b)
        better = sum(b.values()) > sum(a.values())
        print(f"      seed 9500: {ab9}-{ba9} discordant, p={p9:.4f}, "
              f"T_a=20 {'ahead' if better else 'BEHIND'}")
        print(f"      -> G-1 {'PASS' if better else 'FAIL'}: the direction "
              f"{'replicates' if better else 'DOES NOT replicate -- the seed-5000 result was noise'}.")

    print("\n  G-2 POOLED ACROSS BOTH SEEDS (discordants pool; pairing stays inside each seed):")
    pooled = exact(tot_ab, tot_ba)
    print(f"      {tot_ab}-{tot_ba} discordant over 100 paired episodes   p={pooled:.4f}")
    if pooled < 0.01:
        print("      -> G-2 PASS at p<0.01. The headline is safe to publish: T_a=20 beats T_a=10\n"
              "         on accuracy AND on energy, so it is a strict improvement, not a trade.")
    elif pooled < 0.05:
        print("      -> G-2 PASS but only just. Report the pooled p and the per-seed split; do not\n"
              "         round it away.")
    else:
        print("      -> G-2 FAIL. The seed-5000 p=0.0490 did not survive a second seed. The -41.4%\n"
              "         headline rests on an unresolved accuracy difference and must be restated\n"
              "         as an energy-only result (0.5005 -> 0.4409 J/step, which stands regardless).")

    print("\n  Pooled rates (unpaired, for reporting only -- the test above is the evidence):")
    for ta, idx in (("T_a=10", 0), ("T_a=20", 1)):
        k = sum(sum(arms[s][idx].values()) for s in arms if arms[s][idx])
        n = sum(len(arms[s][idx]) for s in arms if arms[s][idx])
        lo, hi = wilson(k, n)
        print(f"      {ta}  {k}/{n} = {100 * k / n:.0f}%   95% Wilson [{100 * lo:.1f}, {100 * hi:.1f}]")


if __name__ == "__main__":
    main()
