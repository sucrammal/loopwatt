r"""Price ActTune's latency budget against the measured delay-step curve.

WHAT THIS CRITICISES AND WHY IT IS FAIR. ActTune (arXiv:2610.08444) selects a GPU operating point
from an offline lookup table, choosing "the table with the lowest estimated GPU energy whose mean
inference latency rises at most 10% relative to the same precision selector at the fixed reference
point". Its reported DVFS configurations land at +7.79% to +8.63% mean latency, inside that budget.
The budget is a PERCENTAGE OF LATENCY.

On an asynchronous chunked controller the binding constraint is not a percentage. A chunk computed
from obs(s) lands at s+d where d = ceil(L/dt), so latency is converted to staleness in whole control
steps. Inside a step, extra latency changes nothing: the chunk lands on the same tick either way.
One nanosecond past the step boundary, staleness rises by a whole control period and the policy pays
accuracy for it. The constraint is therefore a STEP FUNCTION OF LATENCY, and a percentage budget is
the wrong shape in both directions:

  * TOO LOOSE. A state near the top of its step has almost no room. +8% on a 195 ms state at 20 Hz
    crosses into d=5 and buys a success-rate drop that no energy saving on this board recovers.
  * TOO STRICT. A state near the bottom of its step has free latency that the budget forbids. At
    LIBERO's 20 Hz the free room averages dt/2 = 25 ms, which is 25% of a 100 ms state -- two and a
    half times the budget ActTune allows itself.

Neither direction is visible without a success-vs-delay curve, and ActTune reports none. This script
is the quantitative form of that argument: it applies ActTune's own +10% rule to every state we have
measured and prices the result in energy per success.

WHAT THIS STRUCTURALLY CANNOT SEE, stated before the numbers:

  1. **Different policy, different success curve.** ActTune runs OpenVLA-OFT and pi-0.5 at 97-98%
     success. We run SmolVLA at 74-76%. The d-curve here is SmolVLA's, so the MAGNITUDE of every
     penalty below is ours, not theirs. The MECHANISM -- a percentage budget cannot see a step
     boundary -- is a property of chunked async control and does not depend on which policy runs.
     `regime()` below quantifies how much the magnitude shrinks at their success level.
  2. **Different hardware.** Their reference is an RTX A6000 at 1800 MHz / 300 W; ours is an AGX
     Orin. The latency values here are ours.
  3. **One task.** libero_spatial[0], as everywhere else in this project.
  4. **dt = 50 ms** is LIBERO's 20 Hz. The real SO-100 rig runs 30 Hz (33.3 ms), which SHRINKS the
     free room to 16.7 ms and makes the too-strict direction weaker and the too-loose direction
     worse. `rates()` prints that dependence.

RUN: python3 analysis/acttune_budget.py
"""

import sys

from e_succ_frontier import (SUCCESS, SUCCESS_N, SUCCESS_NOBS, SUCCESS_RATE, SUCCESS_SRC,
                             E_ARM_OK_J, E_ARM_FAIL_J, success_rate)
from slack_value import cells

BUDGET = 0.10          # ActTune's stated latency budget, Section 3.4.
ACTTUNE_APPLIED = 0.0863   # the worst of their reported +7.79..+8.63% actual increases.
DT_MS = 50.0           # LIBERO, 20 Hz.
CHUNKS_OK, CHUNKS_FAIL = 8, 29   # ceil(80/10) and ceil(285/10) chunks per attempt, T_a=10.


def d_of(lat_ms, dt=DT_MS):
    return int(-(-lat_ms // dt))


def e_succ_at(d, e_chunk):
    """Joules per success for a state whose per-chunk SoC energy is e_chunk and whose delay is d."""
    p = success_rate(d)
    if not p:
        return float("inf")
    per_attempt = (p * (E_ARM_OK_J + e_chunk * CHUNKS_OK)
                   + (1 - p) * (E_ARM_FAIL_J + e_chunk * CHUNKS_FAIL))
    return per_attempt / p


def main(path):
    rows = cells(path)
    print("ActTune's +10% latency budget applied to our measured AGX states, priced on the "
          f"measured SmolVLA delay curve\n({SUCCESS_SRC}, LIBERO 20 Hz, dt={DT_MS:.0f} ms)")
    # The header used to claim "n=50/point". It was never true of the shipped curve and is not true
    # of the measured one either: n runs from 10 to 170 across the points, and the d=2 arm that the
    # steepest part of the curve depends on is the THINNEST. Print the real n so no reader assumes
    # a uniform 50, and so a thin point is visible at the moment its number is used.
    print("success curve (rate, n): "
          + "  ".join(f"d={d}:{100 * SUCCESS_RATE[d]:.0f}%/n={SUCCESS_NOBS.get(d, '?')}"
                      for d in sorted(SUCCESS_RATE)))
    thin = [d for d, n in SUCCESS_NOBS.items() if n < 50]
    if thin:
        print(f"  NOTE: d={thin} have n<50, below this project's measured resolution floor. "
              "Any cost quoted at those delays is provisional.")
    print(f"  {'state':<32} {'dtype':<16} {'L ms':>6} {'d':>2} {'free ms':>7} "
          f"{'+10% ms':>7} {'d after':>7} {'E_succ J':>8} {'after':>8} {'cost':>7}")

    crossed, safe = [], []
    for r in sorted(rows, key=lambda r: r["lat"]):
        d0 = d_of(r["lat"])
        free = d0 * DT_MS - r["lat"]
        spend = r["lat"] * BUDGET
        d1 = d_of(r["lat"] * (1 + BUDGET))
        e0, e1 = e_succ_at(d0, r["e"]), e_succ_at(d1, r["e"])
        pen = 100 * (e1 - e0) / e0
        (crossed if d1 > d0 else safe).append((r, d0, d1, free, spend, e0, e1, pen))
        mark = "  <- CROSSES" if d1 > d0 else ""
        print(f"  {r['tag']:<32} {r['dtype']:<16} {r['lat']:>6.1f} {d0:>2} {free:>7.1f} "
              f"{spend:>7.1f} {d1:>7} {e0:>8.0f} {e1:>8.0f} {pen:>+6.1f}%{mark}")

    print(f"\n  {len(crossed)} of {len(rows)} measured states cross a delay-step boundary inside "
          f"ActTune's own +10% budget.")
    if crossed:
        worst = max(crossed, key=lambda t: t[7])
        r, d0, d1, free, spend, e0, e1, pen = worst
        print(f"  worst: {r['tag']} {r['dtype']} at {r['lat']:.1f} ms has only {free:.1f} ms of free "
              f"latency, so spending the {spend:.1f} ms the budget allows moves d={d0}->{d1}, "
              f"success {100 * success_rate(d0):.0f}%->{100 * success_rate(d1):.0f}%, "
              f"E_succ {e0:.0f}->{e1:.0f} J ({pen:+.1f}%).")
        print(f"  ActTune's configurations actually land at +{100 * ACTTUNE_APPLIED:.2f}% latency, so "
              f"this is inside what they report, not a worst case we invented.")

    # The other direction: free latency the percentage budget forbids.
    print("\n  the too-strict direction -- free latency a percentage budget leaves unspent:")
    for r, d0, d1, free, spend, *_ in sorted(safe, key=lambda t: -(t[3] - t[4]))[:5]:
        print(f"    {r['tag']:<32} {r['dtype']:<16} free {free:>5.1f} ms vs budget {spend:>5.1f} ms"
              f"  -> {free / spend:>4.1f}x the budget is free and unused")
    if safe:
        mean_free = sum(t[3] for t in safe) / len(safe)
        mean_bud = sum(t[4] for t in safe) / len(safe)
        print(f"    mean over the {len(safe)} non-crossing states: {mean_free:.1f} ms free against a "
              f"{mean_bud:.1f} ms budget ({mean_free / mean_bud:.2f}x). Expected free room is "
              f"dt/2 = {DT_MS / 2:.1f} ms, independent of the state.")


def regime(path):
    r"""Why ActTune's DVFS gain is 4.15 points and ours is 41%: the failure channel is success-rate
    dependent.

    `E_succ = E_attempt_mean / p`. The misranking we measure exists because moving one power state
    changes p, and the 1/p factor amplifies it. At p near 1 that factor is flat: 0.97 -> 0.955 (their
    W4A4 drop) multiplies E_succ by 1.016. At our 0.76 -> 0.62 it multiplies by 1.23. So the regime
    where watt-tuning misranks is the LOW-SUCCESS regime, which is the embedded regime -- smaller
    models, harder tasks, no workstation GPU. This is not a disagreement with ActTune; it is a
    statement about when their metric's denominator does any work.
    """
    print("\n\n  regime: how much of the misranking survives at ActTune's success level\n")
    print(f"  {'policy / regime':<34} {'p at best d':>11} {'p one step worse':>17} "
          f"{'E_succ penalty':>15}")
    for name, p_hi, p_lo in (
            ("ours: SmolVLA, LIBERO spatial[0]", SUCCESS[4] / SUCCESS_N, SUCCESS[5] / SUCCESS_N),
            ("ActTune: pi-0.5 W4A4 (reported)", 0.984, 0.955),
            ("ActTune: OpenVLA-OFT W4A8 (rep.)", 0.970, 0.955)):
        # Energy per attempt held fixed, so the penalty is purely the 1/p factor and the
        # failure-length mix. Upper bound on their side: attempts cost the same either way.
        pen = 100 * (p_hi / p_lo - 1)
        print(f"  {name:<34} {p_hi:>11.3f} {p_lo:>17.3f} {pen:>14.1f}%")
    print("\n  -> the failure channel is nearly inert above ~95% success. ActTune's own DVFS ablation "
          "beats\n     the best FIXED operating point by 4.15 points, which is what a near-inert "
          "denominator predicts.\n     Our 41% is the same metric in the regime where the "
          "denominator moves.")


def rates(path):
    """The free-latency result is a control-rate claim, so state its rate dependence."""
    print("\n\n  control-rate dependence of the free latency (the quantisation slack):\n")
    print(f"  {'rate':>8} {'dt ms':>7} {'mean free ms':>13} {'as % of a 180 ms state':>24}")
    for hz in (10, 20, 30, 50, 100):
        dt = 1000.0 / hz
        print(f"  {hz:>6} Hz {dt:>7.1f} {dt / 2:>13.1f} {100 * (dt / 2) / 180:>23.1f}%")
    print("\n  -> free latency is dt/2 whatever the hardware, so the faster the robot the less room "
          "ANY\n     power scheduler has. At 100 Hz a +10% budget on a 180 ms state (18 ms) exceeds "
          "the whole\n     5 ms of free room, and every spend crosses a boundary.")


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else "results/smolvla_feasibility.csv"
    main(p)
    regime(p)
    rates(p)
