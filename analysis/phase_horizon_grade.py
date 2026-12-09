r"""Does a phase-conditioned chunk horizon beat the best static one?

WHY THE REFERENCE IS STATIC T_a=20. It is the measured E_succ optimum: 292 J against 498 J at
T_a=10, and it wins on BOTH axes at once -- 62% -> 80% success (paired exact McNemar p=0.0490,
`analysis/staleness_split.py`) and 0.5005 -> 0.4409 J per control step. T_a=20 vs 30 vs 40 is
unresolved (p=0.1796), so the accuracy curve is flat above 20 and 20 is simply the cheapest point
that is resolved-better than 10. A controller has to beat THAT, not T_a=10.

HOW ENERGY IS COMPOSED HERE, AND WHY IT USES MEASURED SHARES. A mixed-horizon episode runs part of
its steps at T_a_hi and the rest at T_a_lo, so its energy per control step is the share-weighted
mix of the two. The shares are read from each episode's own `phase_steps` column rather than from
the nominal 64.2% -- because the horizon CHANGES the shares: a long chunk in reach may lengthen or
shorten reach itself, and using nominal shares would hide exactly that feedback.

WHAT THIS STRUCTURALLY CANNOT SEE.
  1. One task, `libero_spatial[0]`, at one delay (d=4). Inherits B3.
  2. NO DOSE (see `sim/run_phase_horizon.sh`): a FAIL cannot separate "reach dislikes long chunks"
     from "long chunks keep the arm in reach longer". A PASS is unaffected by this.
  3. The power table is n=1 per cell with a 0.024 W replicate floor, so E_succ differences below
     that floor are ties, and absolute joules carry the arm model's unmeasured quiescent term (B4).

RUN: python3 analysis/phase_horizon_grade.py sim/results/phase_horizon.csv
"""

import collections
import csv
import sys
from math import comb, sqrt

sys.path.insert(0, "analysis")
from e_succ_frontier import E_ARM_OK_J, E_ARM_FAIL_J, STEPS_OK, STEPS_FAIL   # noqa: E402
from slack_value import cells as power_cells                                 # noqa: E402

DT = 50.0
FLOOR_J = 0.024 * 8          # 0.024 W replicate floor over one 8-chunk successful attempt


def mcnemar(a, b):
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


def e_per_step(s, ta):
    period, L = ta * DT, s["lat"]
    if L <= period:
        return (s["busy"] * L / 1000.0 + s["idle"] * (period - L) / 1000.0) / ta
    return (s["busy"] * L / 1000.0) / (L / DT)


def e_succ(eps, p):
    if not p:
        return float("inf")
    return (p * (E_ARM_OK_J + eps * STEPS_OK)
            + (1 - p) * (E_ARM_FAIL_J + eps * STEPS_FAIL)) / p


def main(path, power="results/smolvla_feasibility.csv"):
    succ, share, cfg = collections.defaultdict(dict), collections.defaultdict(list), {}
    for r in csv.DictReader(open(path)):
        ph = r["phase_ta_hi"]
        succ[ph][int(r["episode"])] = int(r["success"])
        cfg[ph] = (int(r["ta_lo"]), int(r["ta_hi"]), int(r["d"]))
        steps = {}
        for part in (r["phase_steps"] or "").split("|"):
            if ":" in part:
                k, v = part.split(":")
                steps[k] = int(v)
        tot = sum(steps.values()) or 1
        if ph == "all":
            share[ph].append(1.0)
        elif ph == "none":
            share[ph].append(0.0)
        else:
            share[ph].append(steps.get(ph, 0) / tot)
    if not succ:
        print(f"no rows in {path}")
        return

    ta_lo, ta_hi, d = next(iter(cfg.values()))
    print(f"Phase-conditioned chunk horizon, libero_spatial[0], d={d}, "
          f"T_a={ta_hi} during the named phase and T_a={ta_lo} elsewhere\n")

    states = [s for s in power_cells(power) if s["lat"] <= d * DT]
    ref = succ.get("none")
    if not ref:
        print("no static-T_a reference cell (`none`); nothing is gradeable")
        return

    print(f"  {'hi-horizon phase':<18} {'share of steps':>14} {'success':>9} {'rate':>6} "
          f"{'95% Wilson':>15} {'J/step':>8} {'E_succ':>8} {'p vs static':>12}")
    out = {}
    for ph in ("none", "reach", "retreat", "all"):
        if ph not in succ:
            continue
        v = succ[ph]
        k, n = sum(v.values()), len(v)
        pr, fr = k / n, sum(share[ph]) / len(share[ph])
        best = min(states, key=lambda s: fr * e_per_step(s, ta_hi) + (1 - fr) * e_per_step(s, ta_lo))
        eps = fr * e_per_step(best, ta_hi) + (1 - fr) * e_per_step(best, ta_lo)
        es = e_succ(eps, pr)
        wl, wh = wilson(k, n)
        p, ab, ba = (1.0, 0, 0) if ph == "none" else mcnemar(ref, v)[:3]
        out[ph] = {"p": pr, "eps": eps, "es": es, "mc": p, "ab": ab, "ba": ba, "fr": fr}
        label = f"(none, static {ta_lo})" if ph == "none" else (
            f"(all, static {ta_hi})" if ph == "all" else ph)
        tail = "reference" if ph == "none" else f"{ab}-{ba}  p={p:.4f}"
        print(f"  {label:<18} {100 * fr:>13.1f}% {str(k) + '/' + str(n):>9} {100 * pr:>5.0f}% "
              f"[{100 * wl:>4.0f},{100 * wh:>4.0f}] {eps:>8.4f} {es:>8.0f} {tail:>12}")

    # ---- G-1 ------------------------------------------------------------------------------------
    print(f"\n  G-1 IS THE CONTROLLER FREE? A hi-horizon phase must not resolve worse than "
          f"static T_a={ta_lo}.")
    free = [ph for ph in out if ph not in ("none",) and out[ph]["mc"] >= 0.05]
    hurt = [ph for ph in out if ph not in ("none",) and out[ph]["mc"] < 0.05]
    print(f"      free: {', '.join(free) or 'none'}    resolves worse: {', '.join(hurt) or 'none'}")
    print(f"      -> G-1 {'PASS' if any(p in free for p in ('reach', 'retreat')) else 'FAIL'}: "
          f"{'a long horizon is free over at least one major phase.' if any(p in free for p in ('reach', 'retreat')) else 'every conditioned phase costs accuracy, so the horizon cannot be raised by phase.'}")

    # ---- G-2 ------------------------------------------------------------------------------------
    print(f"\n  G-2 IS IT THE CONDITIONING, OR JUST A BIGGER HORIZON? static T_a={ta_hi} vs "
          f"static T_a={ta_lo}:")
    if "all" in out:
        a = out["all"]
        print(f"      static {ta_hi}: {100 * a['p']:.0f}%  vs  static {ta_lo}: "
              f"{100 * out['none']['p']:.0f}%   {a['ab']}-{a['ba']}  p={a['mc']:.4f}")
        # UNRESOLVED IS NOT EQUIVALENT. The first version of this gate called the static T_a=40
        # cell "free" on p>=0.05 alone, and it had dropped 78% -> 60% (14-5 discordant, p=0.0636).
        # At n=50 the Wilson half-width is ~14 points, so failing to resolve an 18-point drop says
        # the test is underpowered, not that the drop is absent. Non-inferiority needs the POINT
        # ESTIMATE inside a stated margin as well as a non-significant test.
        margin = 0.05
        if a["mc"] >= 0.05 and a["p"] >= out["none"]["p"] - margin:
            print(f"      -> NO CONTROLLER NEEDED. T_a={ta_hi} is free as a STATIC setting (within\n"
                  f"         {100 * margin:.0f} points and unresolved), so pin it and stop.")
        elif a["mc"] >= 0.05:
            print(f"      -> UNDERPOWERED, NOT FREE. static T_a={ta_hi} is {100 * (out['none']['p'] - a['p']):.0f} points below\n"
                  f"         static T_a={ta_lo} but does not resolve at n=50. Do NOT read this as equivalence;\n"
                  f"         it needs n~100 to settle. The conditioned cells are graded on their own merits.")
        elif free:
            print(f"      -> G-2 PASS. The big horizon costs accuracy applied everywhere but NOT when\n"
                  f"         restricted to {', '.join(free)}, so the phase conditioning is what buys it.")
        else:
            print(f"      -> G-2 FAIL. The big horizon costs accuracy everywhere, conditioned or not.")
    else:
        print("      no `all` cell -- cannot separate conditioning from the horizon itself")

    # ---- G-3 ------------------------------------------------------------------------------------
    print(f"\n  G-3 DOES IT PAY? E_succ against static T_a={ta_lo} "
          f"(ties below the {FLOOR_J:.2f} J replicate floor):")
    base = out["none"]["es"]
    win = min((o["es"], ph) for ph, o in out.items())
    for ph, o in sorted(out.items(), key=lambda kv: kv[1]["es"]):
        d_es = o["es"] - base
        tag = "tie (below floor)" if abs(d_es) < FLOOR_J else (
            f"{100 * d_es / base:+.1f}%" + ("  <- best" if (o["es"], ph) == win else ""))
        print(f"      {ph:<10} {o['es']:>7.0f} J   {tag}")
    gain = base - win[0]
    print(f"      -> G-3 {'PASS' if gain > FLOOR_J else 'FAIL'}: "
          f"{f'the best cell ({win[1]}) saves {gain:.0f} J = {100 * gain / base:.1f}% of E_succ.' if gain > FLOOR_J else f'no cell beats static T_a={ta_lo} by more than the replicate floor. Pin the horizon; a controller adds nothing.'}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sim/results/phase_horizon.csv")
