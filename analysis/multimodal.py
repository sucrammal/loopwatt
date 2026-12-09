r"""Do K and T_a come alive on a task with the structure they need? 2x2 plus a symmetry control.

WHY THIS RUN EXISTS. Both knobs are degenerate on `libero_spatial[0]`, for different reasons.
  K is ALL COST, NO BENEFIT. Latency scales 304.6 -> 641.1 ms from K=1 to K=10 -- a 2.1x range, so
  K is a genuine latency knob -- while success does not separate: K=1 90% vs K=10 70% at n=10,
  p=0.6250, K=1 nominally AHEAD (`analysis/libero_gate.py`). That n is below the n=50 floor this
  project measured, so "degenerate" there means "underpowered and pointless", not "proven flat".
  T_a WORKS BUT IS UNEXPLAINED. T_a=20 beats T_a=10 by -38% E_succ at p=0.0070 over n=100 paired,
  and nothing in the project says why MORE open-loop commitment should help.

THE TASK PROPERTY EACH NEEDS. K is the flow-matching integration step count; too few steps hurt only
on a MULTIMODAL action distribution, where a short sampler averages the modes and commands the gap
between them. `libero_10[8]`, "put both moka pots on the stove", has two IDENTICAL interchangeable
objects. T_a commits before re-observing, which a HARD SUBGOAL BOUNDARY should punish: across
release -> reach-the-second-pot the right action changes discretely. The same task has exactly one.

THE CONTROL IS THE POINT. `libero_10[3]`, "put the black bowl in the bottom drawer and close it", is
long-horizon and multi-stage but has ONE object and no interchangeable targets. Without it, a K win
on task 8 is indistinguishable from "long tasks reward more denoising".

WHAT THIS STRUCTURALLY CANNOT SEE, AND IT IS THE BIG ONE. Delay is pinned at d=2 in every cell, so
these are ACCURACY-ONLY numbers under the counterfactual that K is free. K=10 really costs 641 ms
= d=13 at 20 Hz and would fail on staleness alone. **No cell here is an energy result.** A K win is
a licence to then pay 2.1x latency for it, which E_succ pricing would still have to clear.

RUN: python3 analysis/multimodal.py sim/results/multimodal.csv
"""

import collections
import csv
import sys

sys.path.insert(0, "analysis")
from stats import mcnemar, wilson   # noqa: E402

BAND = 14.0  # Wilson half-width at n=50, in points -- the n=50 noise floor this project measured


def load(path):
    cells = collections.defaultdict(dict)
    for r in csv.DictReader(open(path)):
        if r["rtc"] != "guided":
            continue
        key = (int(r["task_id"]), int(r["k"]), int(r["ta"]))
        cells[key][int(r["episode"])] = int(r["success"])
    return cells


def rate(v):
    return 100 * sum(v.values()) / len(v) if v else float("nan")


def show(label, a, b):
    """Paired contrast b vs a. Returns (delta_points, p) or None if a cell is missing."""
    if not a or not b:
        print(f"  {label:<46} incomplete")
        return None
    p, ab, ba, n = mcnemar(a, b)
    d = rate(b) - rate(a)
    tag = "resolved" if p < 0.05 else "unresolved/underpowered"
    print(f"  {label:<46} {rate(a):>5.0f}% -> {rate(b):>5.0f}%  {d:>+6.1f}  "
          f"{ab}-{ba}  p={p:.4f}  {tag}")
    return d, p


def main(path):
    c = load(path)
    if not c:
        print(f"no rows in {path}")
        return
    print("libero_10[8] 'put both moka pots on the stove' -- TWO IDENTICAL TARGETS, one subgoal boundary")
    print("libero_10[3] 'put the black bowl in the bottom drawer and close it' -- ONE object (control)")
    print("\n  all cells: d=2 pinned, seed 12000, n=50 paired on shared initial states\n")
    print(f"  {'task':>6} {'K':>3} {'T_a':>4} {'success':>10} {'rate':>7} {'95% Wilson':>16}")
    for key in sorted(c):
        v = c[key]
        k_, n_ = sum(v.values()), len(v)
        lo, hi = wilson(k_, n_)
        print(f"  {key[0]:>6} {key[1]:>3} {key[2]:>4} {f'{k_}/{n_}':>10} {100 * k_ / n_:>6.0f}% "
              f"[{100 * lo:>5.1f},{100 * hi:>5.1f}]")

    g = lambda t, k, ta: c.get((t, k, ta), {})   # noqa: E731

    print("\n  --- G-1 IS K ALIVE ON THE SYMMETRIC TASK? (K=10 vs K=1, matched T_a)")
    k20 = show("task 8, T_a=20: K=1 -> K=10", g(8, 1, 20), g(8, 10, 20))
    k10 = show("task 8, T_a=10: K=1 -> K=10", g(8, 1, 10), g(8, 10, 10))
    best = max([x for x in (k20, k10) if x], key=lambda t: t[0], default=None)
    if best is None:
        print("      cannot grade")
    elif best[1] < 0.05 and best[0] > 0:
        print(f"      -> G-1 PASS: K buys {best[0]:+.1f} points on a task with two identical targets,\n"
              f"         resolved at p={best[1]:.4f}. For the first time in this project K has an\n"
              f"         ACCURACY benefit to trade against its 2.1x latency cost.")
    else:
        print(f"      -> G-1 FAIL: the best K contrast is {best[0]:+.1f} points at p={best[1]:.4f}.\n"
              f"         K is dead even on a task built to suit it. Report K as a knob that costs\n"
              f"         2.1x latency and returns nothing, on a task WITH genuine target symmetry --\n"
              f"         which is a much stronger negative than the n=10 spatial[0] result.")

    print("\n  --- G-2 IS IT THE SYMMETRY, OR JUST A LONG TASK? (same contrast on the 1-object control)")
    ctl = show("task 3 (control), T_a=20: K=1 -> K=10", g(3, 1, 20), g(3, 10, 20))
    if k20 and ctl:
        gap = k20[0] - ctl[0]
        print(f"      K effect on symmetric task {k20[0]:+.1f} pts, on control {ctl[0]:+.1f} pts, "
              f"difference {gap:+.1f}")
        if gap > BAND:
            print(f"      -> G-2 PASS: the K effect is {gap:.1f} points larger where the targets are\n"
                  f"         interchangeable, beyond the {BAND:.0f}-point n=50 band. MODE-AVERAGING is\n"
                  f"         the mechanism, and K's value is predictable from task symmetry.")
        elif ctl[0] > BAND:
            print(f"      -> G-2 FAIL: K helps the ONE-OBJECT control too ({ctl[0]:+.1f} pts). The driver\n"
                  f"         is episode length or difficulty, not multimodality. Do not call it symmetry.")
        else:
            print(f"      -> G-2 INCONCLUSIVE: both effects inside the {BAND:.0f}-point band at n=50.\n"
                  f"         State the point estimates; n=50 cannot separate them.")

    print("\n  --- G-3 DOES THE T_a OPTIMUM MOVE WITH TASK STRUCTURE? (H1's claim, in the knob that pays)")
    print("      reference: on libero_spatial[0], T_a=20 BEAT T_a=10 by +16 pts, p=0.0070, n=100")
    t1 = show("task 8, K=1:  T_a=10 -> T_a=20", g(8, 1, 10), g(8, 1, 20))
    t10 = show("task 8, K=10: T_a=10 -> T_a=20", g(8, 10, 10), g(8, 10, 20))
    if t1:
        if t1[0] < 0 and t1[1] < 0.05:
            print(f"      -> G-3 PASS, AND IT IS THE BEST OUTCOME HERE: the sign REVERSES ({t1[0]:+.1f} pts,\n"
                  f"         p={t1[1]:.4f}). T_a=10 wins on a task with a hard subgoal boundary while T_a=20\n"
                  f"         wins on a single-stage task. The optimal horizon is TASK-DEPENDENT, which is\n"
                  f"         H1's claim in the one knob with a 38% effect -- and it means a controller that\n"
                  f"         picks T_a per task has something real to pick between.")
        elif t1[0] < 0:
            print(f"      -> G-3 PARTIAL: the sign reverses ({t1[0]:+.1f} pts) but does not resolve\n"
                  f"         (p={t1[1]:.4f}). Per this project's own calibration that is UNDERPOWERED, not\n"
                  f"         absent. Worth a second seed: a resolved reversal is an H1 result.")
        else:
            print(f"      -> G-3 FAIL: T_a=20 still ahead ({t1[0]:+.1f} pts). The horizon preference does not\n"
                  f"         flip even across a subgoal boundary, so T_a=20 looks task-independent and the\n"
                  f"         headline generalises -- good for the recommendation, bad for H1.")

    print("\n  --- G-4 INTERACTION: does K matter only at the long horizon?")
    if k20 and k10:
        print(f"      K effect at T_a=20 {k20[0]:+.1f} pts, at T_a=10 {k10[0]:+.1f} pts")
        if abs(k20[0] - k10[0]) > BAND:
            print(f"      -> interaction of {k20[0] - k10[0]:+.1f} pts exceeds the band. K's benefit depends on\n"
                  f"         the horizon, so the mechanism is error accumulated over a long COMMITMENT, not\n"
                  f"         mode-averaging at the grasp. Report it as that, not as G-1's story.")
        else:
            print(f"      -> no interaction beyond the band: K behaves the same at both horizons, so the two\n"
                  f"         knobs are separable here and can be tuned independently on this task.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sim/results/multimodal.csv")
