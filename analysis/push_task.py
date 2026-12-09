r"""Does delay intolerance track GRASP PRECISION? Grade the non-prehensile task against two graspers.

WHAT IS BEING TESTED, AND WHY IT IS A MECHANISM AND NOT A THIRD SAMPLE. The project's load-bearing
task claim is that the value of power tuning is set by delay tolerance, which varied 8x between
`libero_spatial[0]` (hard grasp) and `libero_object[0]` (easy grasp). That is a correlation over
n=2 tasks; the 10-task sweep that was supposed to widen it had 0 of 10 slopes resolve and 4 come
out NEGATIVE, so its IQR is an upper bound, not an estimate.

`libero_goal[5]` -- "push the plate to the front of the stove" -- is the only NON-PREHENSILE task
in the suites available: no grasp, no instant where millimetre precision gates success. If the
curve is markedly flatter than the grasping tasks, the 8x spread has an explanation ("delay
intolerance tracks grasp precision") rather than just a range. If it is just as steep, precision is
NOT the mechanism, and that must be known before the claim is written up.

REFERENCES. **CORRECTED 2026-12-09 after audit.** The first version of this file graded against a
`libero_spatial[0]` curve of "d=2 76%, d=4 74%, d=8 52%, d=12 22%", slope -5.5 pts/tick, described as
measured at n=50. **No CSV in this repo contains that curve.** It was carried in from memory and is
retracted. The real references:
  libero_spatial[0]  d=4 13/20 65%, d=8 11/20 55%  -> -2.5 pts/tick  (task_distribution.csv, n=20,
                     and UNRESOLVED on its own: 2-0 discordant, p=0.5000)
  libero_object[0]   d=4 50/50 100%, d=8 47/50 94% -> -1.5 pts/tick  (second_task.csv, n=50)
Note what the corrected numbers do to the grasp-precision story: the two GRASPING tasks are ordered
as grasp difficulty predicts (easy 1.5 < hard 2.5), so precision may well order graspers correctly.
What it cannot do is explain a no-grasp task at 11.5. Read the result as "a second and larger factor
dominates", not as "precision is irrelevant".

READ EVERY "UNRESOLVED" AS "UNDERPOWERED". `analysis/ta_harden.py` showed a 14-point gap failing to
resolve at n=50 (p=0.1185) and resolving only when two seeds pooled to n=100. At n=50 this design
can see a cliff; it cannot see a slope. Point estimates carry the G-2 comparison, and the paired
tests are reported so nobody mistakes an underpowered cell for a null.

RUN: python3 analysis/push_task.py sim/results/push_task.csv
"""

import collections
import csv
import sys

sys.path.insert(0, "analysis")
from stats import mcnemar, wilson                                            # noqa: E402
from e_succ_frontier import ARM_BY_TASK                                      # noqa: E402
from slack_value import cells as power_cells                                 # noqa: E402

DT = 50.0
TA = 20

# CORRECTED 2026-12-09. G-3 below used to import E_ARM_OK_J/STEPS_OK from e_succ_frontier, which are
# measured on `libero_spatial[0]` -- 125 J over 80 steps. This task is `libero_goal[5]`, where the
# same quantities measure 188.3 J over 132.9 steps: the arm term was understated by 51% and the
# episode length by 66%, so every E_succ figure G-3 printed was wrong. The arm constants are
# task-specific and there is no default that is safe across tasks.
E_ARM_OK_J, STEPS_OK, E_ARM_FAIL_J, STEPS_FAIL = ARM_BY_TASK["libero_goal/5"]
REF = {"libero_spatial[0] (hard grasp, n=20)": {4: 13 / 20, 8: 11 / 20},
       "libero_object[0] (easy grasp, n=50)":   {2: 1.0, 4: 1.0, 8: .94, 12: .26}}


def e_per_step(s, ta=TA):
    per, L = ta * DT, s["lat"]
    return ((s["busy"] * L / 1000 + s["idle"] * (per - L) / 1000) / ta if L <= per
            else (s["busy"] * L / 1000) / (L / DT))


def e_succ(eps, p):
    if not p:
        return float("inf")
    return (p * (E_ARM_OK_J + eps * STEPS_OK) + (1 - p) * (E_ARM_FAIL_J + eps * STEPS_FAIL)) / p


def slope(curve, lo, hi):
    """Points of success lost per control tick between two delays."""
    if lo not in curve or hi not in curve:
        return None
    return 100 * (curve[lo] - curve[hi]) / (hi - lo)


def main(path):
    cells = collections.defaultdict(dict)
    for r in csv.DictReader(open(path)):
        if r["k"] != "1" or r["rtc"] != "guided":
            continue
        cells[int(r["d"])][int(r["episode"])] = int(r["success"])
    if not cells:
        print(f"no rows in {path}")
        return
    ds = sorted(cells)
    rate = {d: sum(v.values()) / len(v) for d, v in cells.items()}

    print("libero_goal[5] 'push the plate to the front of the stove' -- NON-PREHENSILE\n")
    print(f"  {'d':>3} {'ms':>6} {'success':>10} {'rate':>6} {'95% Wilson':>16}  vs previous d")
    for i, d in enumerate(ds):
        v = cells[d]
        k, n = sum(v.values()), len(v)
        lo, hi = wilson(k, n)
        tail = ""
        if i:
            p, ab, ba, _ = mcnemar(cells[ds[i - 1]], v)
            tail = (f"{ab}-{ba}  p={p:.4f}"
                    + ("  <- resolved" if p < 0.05 else "  unresolved/underpowered"))
        print(f"  {d:>3} {d * DT:>6.0f} {str(k) + '/' + str(n):>10} {100 * k / n:>5.0f}% "
              f"[{100 * lo:>5.1f},{100 * hi:>5.1f}]  {tail}")

    # ---- G-1 ------------------------------------------------------------------------------------
    print("\n  G-1 IS THE TASK USABLE? d=2 must land in 40-95% to leave headroom to lose.")
    d0 = rate.get(min(ds))
    ok1 = d0 is not None and 0.40 <= d0 <= 0.95
    print(f"      d={min(ds)} at {100 * d0:.0f}%  -> G-1 {'PASS' if ok1 else 'FAIL'}"
          f"{'' if ok1 else ': saturated or floored, the slope is not measurable here.'}")

    # ---- G-2 ------------------------------------------------------------------------------------
    print("\n  G-2 THE MECHANISM -- slope over d=4..8, points of success lost per tick:")
    mine = slope(rate, 4, 8)
    rows = [("libero_goal[5] (NO GRASP)", mine)] + [
        (name, slope(c, 4, 8)) for name, c in REF.items()]
    for name, sl in rows:
        print(f"      {name:<34} {sl:>+6.1f} pts/tick" if sl is not None
              else f"      {name:<34}   n/a")
    sp = max(slope(c, 4, 8) for c in REF.values())  # grade against the STEEPEST grasper
    if mine is None:
        print("      -> cannot grade: need both d=4 and d=8")
    else:
        # The n=50 noise band on a 4-tick slope: a +/-14 point Wilson half-width spread over 4
        # ticks is +/-3.5 pts/tick, so only a gap wider than that means anything.
        # The n=20 spatial reference is itself unresolved (p=0.5000), so the band has to cover ITS
        # uncertainty too: a +/-21 point Wilson half-width at n=20 over 4 ticks is ~5 pts/tick.
        band = 5.0
        if mine < sp - band:
            print(f"      -> G-2 PASS. The non-prehensile task is flatter than the hard grasping task\n"
                  f"         by {sp - mine:.1f} pts/tick, beyond the ~{band:.1f} pts/tick band.\n"
                  f"         That supports DELAY INTOLERANCE TRACKING GRASP PRECISION -- the 8x spread\n"
                  f"         across tasks has a mechanism, not just a range.")
        elif mine > sp + band:
            print(f"      -> G-2 FAIL, and this is the informative failure. The task with NO grasp is\n"
                  f"         STEEPER than the steepest GRASPING task, by {mine - sp:.1f} pts/tick.\n"
                  f"         Grasp precision cannot be the dominant mechanism. It may still order the\n"
                  f"         graspers (easy 1.5 < hard 2.5); a second, larger factor dominates.")
        else:
            print(f"      -> G-2 INCONCLUSIVE. {abs(mine - sp):.1f} pts/tick apart, inside the ~{band:.1f}\n"
                  f"         noise band at n=50. State the point estimates and that n=50 cannot separate\n"
                  f"         them; do NOT report this as 'the same'.")

    # ---- G-3 ------------------------------------------------------------------------------------
    print("\n  G-3 DOES THE FLATNESS PAY? cheapest state admitted at each delay, priced in E_succ:")
    try:
        states = power_cells("results/smolvla_feasibility.csv")
    except OSError:
        print("      power table unreadable; not graded")
        return
    print(f"      {'d':>3} {'budget ms':>10} {'best state':<34} {'L ms':>6} {'E_succ':>8}")
    best = None
    for d in ds:
        feas = [s for s in states if s["lat"] <= d * DT]
        if not feas or not rate[d]:
            print(f"      {d:>3} {d * DT:>10.0f}  (no feasible state, or 0 successes)")
            continue
        w = min(feas, key=lambda s: e_succ(e_per_step(s), rate[d]))
        es = e_succ(e_per_step(w), rate[d])
        best = (es, d, w["tag"]) if best is None or es < best[0] else best
        print(f"      {d:>3} {d * DT:>10.0f} {w['tag']:<34} {w['lat']:>6.1f} {es:>8.0f}")
    if best:
        print(f"\n      -> cheapest overall: d={best[1]} at {best[0]:.0f} J ({best[2]}).")
        print("         CORRECTED 2026-12-09: this used to compare against 'd=4 on libero_spatial[0]'\n"
              "         and read the pushing task's earlier optimum as a finding. Once the frontier's\n"
              "         unverifiable success curve was replaced with the measured one, spatial[0]'s\n"
              "         optimum moved to d=2 as well, so BOTH tasks want the fastest state and the\n"
              "         'earlier optimum' claim is withdrawn. What survives is the slope (G-2), not a\n"
              "         difference in where the optimum sits.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sim/results/push_task.csv")
