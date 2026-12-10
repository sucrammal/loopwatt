r"""Which AGX power state minimises energy per SUCCESSFUL task, once latency is priced in accuracy.

THE RESULT THIS EXISTS TO PRODUCE. Every power-state comparison in this project so far ranked
states by watts, or at best by energy per chunk (`analysis/slack_value.py`). Both are intermediate
numbers. The proposal's metric is `E_succ`, and the thing that makes `E_succ` different is that a
power state sets the inference latency L, L sets the async delay d = ceil(L/dt), and d sets the
SUCCESS RATE. A slower clock therefore does not merely trade watts for time -- it trades watts for
failures, and a failure costs a full 280-step attempt.

That channel IS the coupling H1 asked about. P2 looked for it in the power plateau and found 1.0%,
because the clock barely moves watts once the chunk deadline stops binding. It runs through accuracy
instead, and through accuracy it is enormous: the measured success curve falls from 76% at d<=4 to
4% at d=14, so a clock choice worth 0.04 J/chunk can cost 12 points of success.

THE SUCCESS CURVE (measured, not modelled). n=50 per point from the boundary sweep on
`mikul/hw-sim`, aligned time base, LIBERO-spatial task 0, K=1, T_a=10:

    d      2     3     4     5     8    10    12    14
    succ  38    37    37    31    26    22    11     2     (out of 50)

d<=2 is treated as flat at the d=2 value; the local n=20 sync cell in `sim/results/headline.csv`
read 15/20 = 75%, which agrees. Intermediate d are linearly interpolated between measured points.
**This supersedes the "~500 ms budget" from the n=10 sweeps.** At n=10 the curve looked flat to
d=10; at n=50 it is flat only to d=4 (~200 ms) and then falls steadily, crossing 50% near d=9.

WHY THE EPISODE COST MODEL IS TWO NUMBERS AND NOT A CURVE. From `sim/results/headline.csv`, a
SUCCESSFUL episode costs the same whatever the delay -- 78.2 steps / 127.3 J of arm energy at d=0
against 80.7 steps / 124.7 J at d=10. A failure costs 280-290 steps and ~400 J. So delay does not
make attempts more expensive; it makes more of them fail. Energy per attempt is therefore a
two-point model (success, failure) and the whole delay effect lives in the mixing weight. That is
H4's mechanism stated in one sentence, and it is why SoC-only accounting misranks.

WHAT THIS STRUCTURALLY CANNOT SEE. Four things, all of which bound the claim:

  1. **One task.** libero_spatial[0] only. The success curve's shape is the load-bearing input and
     it has been measured on a single task. A second suite is the first thing that would falsify
     or generalise this.
  2. **Arm energy is uncalibrated.** `PANDA_NOMINAL` is datasheet-shaped, not fitted, and its
     18.0 W quiescent floor is a guess that accounts for roughly half of per-episode arm energy.
     The ranking is robust to it (the floor is a constant per unit time, and successes and failures
     differ by 3.6x in duration), but the absolute joules are not quotable.
  3. **SoC power is uncalibrated tegrastats** on `AGX_MODULE`, n=1 per cell, replicate floor
     0.024 W. Relative scale only.
  4. **Sim success, hardware watts.** The two halves come from different places. That is the
     project's standing compromise, declared in CLAUDE.md, not a new one.

RUN: python3 analysis/e_succ_frontier.py
"""

import sys

from slack_value import T_CHUNK_MS, cells

# ------------------------------------------------------------------------------------------------
# THE SUCCESS CURVE. **THIS FILE HAS NOW PRODUCED TWO WRONG DECOUPLING-GAP NUMBERS. READ THIS
# BEFORE USING SUCCESS FOR ANYTHING.**
#
# Attempt 1, as shipped: a hardcoded table commented "n=50 boundary sweep, aligned time base". It
# reproduces from NO committed CSV. It read 74% at d=4 and made the d=2 and d=4 power states a
# near-tie, 354 vs 356 J, giving a decoupling gap of **+0.5%**.
#
# Attempt 2, mine, 2026-12-09: I replaced it with rates pooled ACROSS FILES -- 80% at d=2 from an
# n=20 cell in one file, 65% at d=4 from n=170 pooled over three others. That produced a 15-point
# gradient and a decoupling gap of **+48.9%**, and I reported H1 as reversed from negligible to
# large. **It was an artifact.** Those files differ in seed, horizon, RTC schedule and initial
# states, and pooling success rates across them manufactures a gradient that paired data does not
# show.
#
# Attempt 3, the measurement that should have been made first: `sim/run_h1_confirm.sh`, both arms at
# n=50, ONE seed, SHARED initial states, paired. Plumbing verified (delay_ms 100 vs 200,
# mean_staleness 6.42 vs 8.40, chunk_d uniformly 2 and 4, stall_steps 2.0 vs 4.0).
#     d=2  36/50 = 72%        d=4  38/50 = 76%        4-2 discordant, p=0.6875
# d=2 is 4 points BELOW d=4 and the contrast does not resolve. On these rates the per-chunk optimum
# and the per-success optimum are **the same state** (MAXN_gpu408), so the decoupling gap is
# **+0.0%**. H1 is not merely small on the delay/power axis -- it has no support there at all.
#
# THE RULE THIS COST US: a success-vs-delay curve may only be built from cells that share a seed,
# a horizon, a schedule and their initial states. Pooling across files is how both wrong numbers
# were produced.
#
# UN-RETRACTED 2026-12-09, and this one is my error in the other direction. I marked the 10-point
# curve below "unverifiable -- reproduces from no CSV" after searching every CSV on `main`. It was
# never on main: it is 500 episodes on the unmerged `mikul/robotwin` branch, merged in 28806ce.
# Three files, one task, one config, and **the same 50 initial states in every cell**:
#     sim/results/hw_sweep.csv        d=2,3,4,5    (200 rows)
#     sim/results/hw_sweep_d67.csv    d=6,7        (100 rows)
#     sim/results/boundary_sweep.csv  d=8,10,12,14 (200 rows)
# Every value matches the retracted table exactly. So this IS the properly paired success-vs-delay
# curve the comment above said we did not have -- 10 points, n=50 each, shared states throughout.
# The lesson is the mirror image of the first one: an audit scoped to one branch cannot conclude
# that data does not exist, only that it is not where it looked.
SUCCESS_SRC = ("libero_spatial[0] K=1 T_a=10 rtc=guided ZEROS, 50 shared initial states per cell; "
               "hw_sweep.csv (d=2-5) + hw_sweep_d67.csv (d=6,7) + boundary_sweep.csv (d=8-14), "
               "merged from mikul/robotwin in 28806ce")
SUCCESS_RATE = {2: .76, 3: .74, 4: .74, 5: .62, 6: .60, 7: .54, 8: .52, 10: .44, 12: .22, 14: .04}
SUCCESS_NOBS = {d: 50 for d in SUCCESS_RATE}

# The T_a=20 cells, kept separate: a DIFFERENT horizon, never merge into the curve above.
SUCCESS_PAIRED_TA20 = {0: .85, 2: .83}   # d0_pair.csv + d0_seed2.csv pooled, n=100 each
# h1_confirm.csv, T_a=10 seed 13000: d=2 72%, d=4 76%, 4-2, p=0.6875. An independent 50 states at
# two of the curve's points; both land inside the curve's Wilson intervals, which is a replication.
SUCCESS_PAIRED_OTHER = {2: .72, 4: .76}
SUCCESS_POOLED_RETRACTED = {0: .78, 2: .80, 4: .65, 5: .55, 7: .46, 8: .55, 9: .52, 20: .00}  # artifact

# Back-compat for callers that still want counts out of 50.
SUCCESS_N = 50
SUCCESS = {d: round(r * 50) for d, r in SUCCESS_RATE.items()}

# THE ARM CONSTANTS ARE TASK-SPECIFIC. Verified 2026-12-09 against sim/results/headline.csv, which
# is what the original comment cited: measured 126.3+-6 J / 79.2+-4 steps on success and
# 423.0+-22 J / 282.9+-5 on failure, against the 125/80/400/285 below -- within 1% on three of four
# and 5.4% low on failure energy. **Good for libero_spatial[0] and WRONG everywhere else**: the same
# quantities measure 188 J / 133 steps on libero_goal[5], 196 J / 147 on libero_object[0], and
# 551 J / 379 on libero_10. Anything pricing E_succ on another task must use ARM_BY_TASK, not these.
STEPS_OK, STEPS_FAIL = 80.0, 285.0
E_ARM_OK_J, E_ARM_FAIL_J = 125.0, 400.0
ARM_BY_TASK = {            # (E_ok J, steps_ok, E_fail J, steps_fail), measured per task
    "libero_spatial/0": (126.3, 79.2, 423.0, 282.9),
    "libero_goal/5":    (188.3, 132.9, 394.4, 308.8),
    "libero_object/0":  (195.6, 146.5, 426.1, 343.5),
    "libero_10/8":      (550.5, 378.9, 854.0, 602.0),
}
TA = 10


def success_rate(d):
    """Linear interpolation between measured points; flat below the first and above the last."""
    ds = sorted(SUCCESS)
    if d <= ds[0]:
        return SUCCESS[ds[0]] / SUCCESS_N
    if d >= ds[-1]:
        return SUCCESS[ds[-1]] / SUCCESS_N
    for a, b in zip(ds, ds[1:]):
        if a <= d <= b:
            f = (d - a) / (b - a)
            return (SUCCESS[a] + f * (SUCCESS[b] - SUCCESS[a])) / SUCCESS_N
    raise AssertionError


def e_succ(state):
    """Expected joules per successful task at this power state. SoC + arm, over all attempts."""
    d = int(-(-state["lat"] // 50))
    p = success_rate(d)
    chunks_ok = -(-STEPS_OK // TA)
    chunks_fail = -(-STEPS_FAIL // TA)
    soc_ok, soc_fail = state["e"] * chunks_ok, state["e"] * chunks_fail
    per_attempt = p * (E_ARM_OK_J + soc_ok) + (1 - p) * (E_ARM_FAIL_J + soc_fail)
    return d, p, soc_ok, per_attempt / p if p else float("inf")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "results/smolvla_feasibility.csv"
    rows = cells(path)
    for r in rows:
        r["d"], r["p"], r["soc_ok"], r["e_succ"] = e_succ(r)

    print(f"SmolVLA K=1, 2 cams, AGX module rail, T_a={TA} at 20 Hz "
          f"(chunk period {T_CHUNK_MS:.0f} ms)")
    print(f"success curve n={SUCCESS_N}/point; arm energy uncalibrated; SoC n=1/cell\n")
    print(f"  {'state':<32} {'dtype':<16} {'L ms':>6} {'d':>3} {'succ':>6} "
          f"{'E/chunk J':>9} {'E_soc/ep':>9} {'E_succ J':>9}")
    for r in sorted(rows, key=lambda r: r["e_succ"]):
        print(f"  {r['tag']:<32} {r['dtype']:<16} {r['lat']:>6.1f} {r['d']:>3} "
              f"{100 * r['p']:>5.0f}% {r['e']:>9.4f} {r['soc_ok']:>9.1f} {r['e_succ']:>9.0f}")

    # The misranking, which is the point. Three metrics, three winners -- or not.
    print("\n  winner under each metric:")
    picks = {}
    for name, key in (("busy watts", lambda r: r["busy"]),
                      ("energy per chunk", lambda r: r["e"]),
                      ("energy per success", lambda r: r["e_succ"])):
        w = min(rows, key=key)
        picks[name] = w
        print(f"    {name:<19} -> {w['tag']:<32} {w['dtype']:<16} "
              f"L={w['lat']:>6.1f} ms  d={w['d']}  succ={100 * w['p']:.0f}%  "
              f"E_succ={w['e_succ']:.0f} J")
    a, b = picks["energy per chunk"], picks["energy per success"]
    if a is not b:
        pen = 100 * (a["e_succ"] - b["e_succ"]) / b["e_succ"]
        print(f"\n  per-chunk tuning picks a state that costs {pen:+.1f}% on E_succ "
              f"({a['tag']} at d={a['d']}, {100 * a['p']:.0f}% vs {100 * b['p']:.0f}%).")
    else:
        print("\n  per-chunk and per-success tuning agree here, so the misranking does not bite "
              "at K=1 on this task -- the states that fit under d=4 are also the cheap ones.")

    # What one step of d costs, in the currency the hardware knobs are denominated in.
    print("\n  exchange rate near the knee (what one extra step of delay costs):")
    base = min(rows, key=lambda r: r["e_succ"])
    for extra in (1, 2, 4):
        d = base["d"] + extra
        p = success_rate(d)
        per = p * (E_ARM_OK_J + base["e"] * 8) + (1 - p) * (E_ARM_FAIL_J + base["e"] * 29)
        es = per / p if p else float("inf")
        print(f"    d={base['d']}->{d} ({50 * extra:>3} ms more): succ "
              f"{100 * base['p']:.0f}% -> {100 * p:.0f}%, E_succ {base['e_succ']:.0f} -> {es:.0f} J "
              f"({100 * (es - base['e_succ']) / base['e_succ']:+.1f}%)")
    print(f"\n  so a knob may spend latency only if it buys more than that in watts. One chunk's "
          f"SoC energy is {base['e']:.2f} J against {E_ARM_OK_J + base['e'] * 8:.0f} J for a whole "
          f"successful attempt, i.e. the SoC is "
          f"{100 * base['e'] * 8 / (E_ARM_OK_J + base['e'] * 8):.0f}% of it.")


def h1(path):
    r"""Does the E_succ-optimal power state change with K? That is H1's question, in the right metric.

    Legitimate only because K's degeneracy is itself a measured finding here: more flow steps buy
    sampling variance, not accuracy (`e_gt` +0.28% held-out; sim success flat in K). So K is a pure
    LATENCY knob, success stays a function of d alone, and the K x state grid can be priced from one
    success curve. If K changed accuracy this would need a success curve per K.
    """
    print("\n\n  H1, in E_succ rather than watts: does the optimal state move with K?\n")
    print(f"  {'K':>3}  {'best state for this K':<32} {'dtype':<16} {'L ms':>6} {'d':>3} "
          f"{'succ':>5} {'E_succ J':>9}")
    best_per_k, grid = {}, {}
    for k in ("1", "2", "4", "10"):
        rows = cells(path, k=k)
        if not rows:
            continue
        for r in rows:
            r["d"], r["p"], r["soc_ok"], r["e_succ"] = e_succ(r)
            grid[(k, r["tag"], r["dtype"])] = r
        w = min(rows, key=lambda r: r["e_succ"])
        best_per_k[k] = w
        print(f"  {k:>3}  {w['tag']:<32} {w['dtype']:<16} {w['lat']:>6.1f} {w['d']:>3} "
              f"{100 * w['p']:>4.0f}% {w['e_succ']:>9.0f}")
    tags = {(w["tag"], w["dtype"]) for w in best_per_k.values()}
    print(f"\n  distinct winning states across K: {len(tags)}")
    if len(tags) == 1:
        print("  -> the optimum does NOT move with K. Independent tuning loses nothing, so H1's "
              "joint-tuning claim stays unsupported even in the right metric -- what changed is "
              "H4, the misranking, not H1.")
    else:
        print("  -> the optimum DOES move with K, which is H1's mechanism in the right metric.")
    if grid:
        k_best = min(best_per_k, key=lambda k: best_per_k[k]["e_succ"])
        w = best_per_k[k_best]
        print(f"  global argmin: K={k_best}, {w['tag']} {w['dtype']}, "
              f"E_succ {w['e_succ']:.0f} J at d={w['d']}")
    return best_per_k


if __name__ == "__main__":
    main()
    h1(sys.argv[1] if len(sys.argv) > 1 else "results/smolvla_feasibility.csv")
