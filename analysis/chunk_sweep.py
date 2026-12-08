r"""Grade the T_a sweep: does the horizon matter, does it move the power optimum, is staleness one number?

WHAT T_a CHANGES AND WHY IT NEEDS ITS OWN ENERGY MODEL. Every other knob in this project holds the
chunk period fixed at T_a*dt = 500 ms and moves latency inside it. T_a moves the PERIOD. That makes
the per-chunk energy model from `analysis/slack_value.py` inapplicable as written:

    E_chunk = P_busy*L + P_idle*(T_a*dt - L)

is still correct per chunk, but chunks are no longer comparable to each other -- a T_a=50 chunk
covers 25x the control steps of a T_a=2 chunk. The comparable quantity is energy PER CONTROL STEP,
E_chunk / T_a, and that is what this script composes. Quoting per-chunk energy across a T_a sweep
would make the largest horizon look 25x worse than it is, which is the kind of unit error that the
repo's "say what a metric compares against" rule exists to catch.

THE THREE GATES, as pre-stated in `sim/run_chunk_sweep.sh`:

  G-a  at least one adjacent T_a pair resolved at paired exact McNemar p < 0.05
  G-b  the E_succ-optimal power state differs across T_a  (H1, in the right metric)
  G-c  success at (d, T_a) matches success at (d + (T_a-1)/2, T_a=10)  (staleness is one number)

G-c IS THE INTERESTING ONE AND IT IS A MODEL CHECK, NOT A SWEEP. The project's standing assumption,
never tested, is that the mean staleness d + (T_a-1)/2 summarises what the policy suffers. If that
holds, the whole two-dimensional (d, T_a) accuracy surface collapses to one parameter and the
T_a=10 curve we already have at n=50 predicts every cell. If it fails, d and T_a act through
different mechanisms -- plausibly because d is a CONSTANT offset applied to every action while
(T_a-1)/2 is the mean of a RAMP from 0 to T_a-1, and a policy that corrects its own drift
(`analysis/drift_gain.py`: gain < 1 in every phase) may tolerate a ramp quite differently from a
constant lag. Either answer is publishable; the ramp-vs-offset distinction is the mechanism to
report if it fails.

WHAT THIS CANNOT SEE. The d-curve reference is libero_spatial[0] at n=50, so G-c inherits the
one-task limitation (B3). The power table is uncalibrated tegrastats on 25 s steady-state windows,
n=1 per cell, replicate floor 0.024 W, so G-b's verdict is a ranking claim and not an absolute
energy claim. The arm model's quiescent constant is a datasheet guess contributing 58% of arm
energy, so absolute E_succ joules are not quotable (checkpoint B4).

SUPERSEDED FOR G-c BY `analysis/staleness_split.py`. That script re-ran this comparison as four
matched pairs at equal mean chunk index, all in one seed over the same 50 initial states, with no
interpolated reference point. It confirms G-c's FAIL -- d and T_a are not interchangeable -- but
corrects the mechanism: the effect is not "a ramp is gentler than a lag" but "d is expensive and
T_a is nearly free", since success is FLAT across T_a = 10..40 at d=4 (p=0.6476). Quote the
matched-pair numbers, not the +26 points below, which rests on a cross-seed interpolated d=9.

RUN: python3 analysis/chunk_sweep.py sim/results/chunk_sweep.csv
"""

import collections
import csv
import sys
from math import comb

from e_succ_frontier import (E_ARM_FAIL_J, E_ARM_OK_J, SUCCESS, SUCCESS_N, success_rate)
from slack_value import cells as power_cells

DT_MS = 50.0            # LIBERO, 20 Hz.
STEPS_OK, STEPS_FAIL = 80.0, 285.0
FLOOR_J = 0.024 * 8     # the 0.024 W replicate floor over one 8-chunk successful attempt.


def mcnemar(a, b):
    """Exact paired test over episodes both cells ran. a, b are {episode: 0|1}."""
    eps = sorted(set(a) & set(b))
    ab = sum(1 for e in eps if a[e] and not b[e])
    ba = sum(1 for e in eps if b[e] and not a[e])
    n, k = ab + ba, min(ab, ba)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return p, ab, ba, len(eps)


def load(path):
    """T_a -> {episode: success}, restricted to the aligned K=1 cells this sweep wrote."""
    out = collections.defaultdict(dict)
    d_of = {}
    for r in csv.DictReader(open(path)):
        if r["k"] != "1" or r["rtc"] != "guided":
            continue
        ta = int(r["ta"])
        out[ta][int(r["episode"])] = int(r["success"])
        d_of[ta] = int(r["d"])
    return dict(out), d_of


def e_per_step(state, ta):
    """Energy per CONTROL STEP at this power state and horizon. See the module docstring."""
    period_ms = ta * DT_MS
    lat = min(state["lat"], period_ms)          # an overrun is charged at busy power, not idle
    busy_j = state["busy"] * lat / 1000.0
    idle_j = state["idle"] * max(period_ms - state["lat"], 0.0) / 1000.0
    return (busy_j + idle_j) / ta


def e_succ(state, ta, p):
    """Joules per success: SoC over the whole attempt, plus the modelled arm, divided by p."""
    if not p:
        return float("inf")
    eps = e_per_step(state, ta)
    soc_ok, soc_fail = eps * STEPS_OK, eps * STEPS_FAIL
    per_attempt = p * (E_ARM_OK_J + soc_ok) + (1 - p) * (E_ARM_FAIL_J + soc_fail)
    return per_attempt / p


def main(path, power_path="results/smolvla_feasibility.csv"):
    cells, d_of = load(path)
    if not cells:
        print(f"no aligned K=1 rows in {path}")
        return
    tas = sorted(cells)
    d = d_of[tas[0]]
    if len({v for v in d_of.values()}) != 1:
        print(f"  WARNING: cells span several delays {d_of}; the sweep assumes one fixed d")

    print(f"T_a sweep at d={d} ({d * DT_MS:.0f} ms), aligned time base, K=1, "
          f"libero_spatial[0], seed from the runner\n")
    print(f"  {'T_a':>4} {'period ms':>10} {'mean staleness':>15} {'success':>12} {'rate':>7}")
    for ta in tas:
        v = cells[ta]
        stale = d + (ta - 1) / 2
        print(f"  {ta:>4} {ta * DT_MS:>10.0f} {stale:>15.1f} "
              f"{str(sum(v.values())) + '/' + str(len(v)):>12} "
              f"{100 * sum(v.values()) / len(v):>6.0f}%")

    # ---- G-a ------------------------------------------------------------------------------------
    print("\n  G-a does T_a matter at all? (adjacent pairs, paired exact McNemar)")
    any_resolved = False
    for a, b in zip(tas, tas[1:]):
        p, ab, ba, n = mcnemar(cells[a], cells[b])
        if p < 0.05:
            any_resolved = True
        print(f"    T_a {a:>2} vs {b:>2}  paired n={n}  {ab}-{ba} discordant  p={p:.4f}"
              f"{'  <- resolved' if p < 0.05 else ''}")
    print(f"    -> G-a {'PASS: the horizon changes success.' if any_resolved else
                      'FAIL: success is flat in T_a, so the horizon is a FREE knob and the largest one wins on energy. Report that and stop.'}")

    # ---- G-c ------------------------------------------------------------------------------------
    print("\n  G-c is staleness one number? Compare each (d, T_a) cell against the T_a=10 curve")
    print("      at equal MEAN CHUNK INDEX. A cell (d, T_a) executes chunk indices d..d+T_a-1, so")
    print("      its mean index is d + (T_a-1)/2 -- and the REFERENCE cells are themselves at")
    print("      T_a=10, so they already carry their own (10-1)/2 = 4.5. The reference delay at")
    print("      equal mean index is therefore d_ref = d + (T_a-1)/2 - 4.5, NOT d + (T_a-1)/2.")
    print("      (The first version of this script compared against the latter and double-counted")
    print("      the horizon term, overstating the T_a=20 gap as +66 points.)")
    print(f"      Reference curve n={SUCCESS_N}: {SUCCESS}")
    print(f"\n    {'T_a':>4} {'mean idx':>9} {'d_ref':>6} {'measured':>10} {'predicted':>10} {'gap':>8}  note")
    worst = (None, 0.0)
    for ta in tas:
        v = cells[ta]
        mean_idx = d + (ta - 1) / 2
        d_ref = mean_idx - 4.5
        meas = sum(v.values()) / len(v)
        pred = success_rate(max(d_ref, 0.0))
        gap = meas - pred
        # A cell that stalls is not measuring staleness: stall/chunk = max(0, d - T_a).
        stalls = max(0, d - ta)
        note = f"CONFOUNDED: {stalls} stall(s)/chunk" if stalls else ""
        if not stalls and abs(gap) > abs(worst[1]):
            worst = (ta, gap)
        print(f"    {ta:>4} {mean_idx:>9.1f} {d_ref:>6.1f} {100 * meas:>9.0f}% {100 * pred:>9.0f}% "
              f"{100 * gap:>+7.0f} pts  {note}")
    # Wilson half-width at n=50, p~0.5, is about +/-14 points; anything inside that is not a miss.
    tol = 14.0
    ok = abs(100 * worst[1]) <= tol
    print(f"\n    worst gap among NON-STALLING cells: T_a={worst[0]} at {100 * worst[1]:+.0f} points against a ~±{tol:.0f}-point "
          f"Wilson half-width at n={SUCCESS_N}.")
    print(f"    -> G-c {'PASS: the (d, T_a) surface collapses to mean staleness, so one curve predicts both knobs.' if ok else 'FAIL: d and T_a act differently. Report the mechanism -- d is a CONSTANT lag on every action, (T_a-1)/2 is the mean of a RAMP, and a policy with drift gain < 1 need not suffer them equally.'}")

    # ---- G-b ------------------------------------------------------------------------------------
    print("\n  G-b H1 in the right metric: does the E_succ-optimal power state move with T_a?")
    try:
        states = power_cells(power_path)
    except OSError:
        print(f"    cannot read {power_path}; G-b not graded")
        return
    print(f"    (energy per CONTROL STEP, not per chunk -- a T_a=50 chunk covers 25x the steps of "
          f"a T_a=2 chunk)\n")
    print(f"    {'T_a':>4}  {'best state':<32} {'dtype':<16} {'L ms':>6} {'E_succ J':>9}")
    winners = {}
    for ta in tas:
        v = cells[ta]
        p = sum(v.values()) / len(v)
        if not p:
            print(f"    {ta:>4}  (0 successes -- E_succ infinite, no optimum)")
            continue
        ranked = sorted(states, key=lambda s: e_succ(s, ta, p))
        w = ranked[0]
        winners[ta] = (w["tag"], w["dtype"])
        print(f"    {ta:>4}  {w['tag']:<32} {w['dtype']:<16} {w['lat']:>6.1f} "
              f"{e_succ(w, ta, p):>9.0f}")
    distinct = set(winners.values())
    print(f"\n    distinct winning states across T_a: {len(distinct)}")
    if len(distinct) > 1:
        # A moved argmin only counts if the margin clears the replicate floor.
        margins = []
        for ta in winners:
            v = cells[ta]
            p = sum(v.values()) / len(v)
            ranked = sorted(states, key=lambda s: e_succ(s, ta, p))
            margins.append(e_succ(ranked[1], ta, p) - e_succ(ranked[0], ta, p))
        thin = sum(1 for m in margins if m < FLOOR_J)
        print(f"    -> G-b PASS: the optimum moves with T_a. "
              f"({thin} of {len(margins)} cells win by less than the {FLOOR_J:.2f} J replicate "
              f"floor, so treat those as ties.)")
    else:
        print("    -> G-b FAIL: one state wins at every horizon. Independent tuning of T_a and the "
              "power\n       state loses nothing, so H1 stays unsupported even here. That closes "
              "the last route to H1\n       and should be reported as the negative result it is.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sim/results/chunk_sweep.csv",
         sys.argv[2] if len(sys.argv) > 2 else "results/smolvla_feasibility.csv")
