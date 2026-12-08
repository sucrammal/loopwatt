r"""Grade the GLUESTICK rank sweep: is this the project's first non-degenerate algorithmic knob?

THE KNOB. "Don't Run with Scissors" (ICLR 2026 sub. 21771) prunes a VLA, then re-injects the top-r
singular directions of the gap matrix W_dense - W_pruned as a low-rank correction applied at
inference: h(x) = W_pruned x + A(B^T x). The rank r interpolates the two endpoints exactly --
r=0 is the pruned model, r=min(d_in,d_out) reconstructs dense -- and monotonically in between by
Eckart-Young. `sim/compress.py`'s self-check verifies all three properties numerically.

WHY IT IS DIFFERENT FROM EVERY KNOB BEFORE IT. K, T_a, resolution and VLM depth all changed cost
while leaving success flat, which is why H1 ("the energy-optimal operating point moves with the
algorithmic knob") has never been supported. Rank moves accuracy AND cost in the same direction:
the correction is a real extra matmul of O((d_in + d_out) * r) against the layer's O(d_in * d_out).
A knob that buys accuracy with latency, in a system where latency costs success through delay, is
the first candidate for an INTERIOR optimum.

HOW E_succ IS COMPOSED, AND EVERY ASSUMPTION IT MAKES. G-3 is a COMPOSITION, not a measurement.
Read it as a prediction to be checked, not a result. In order:

  1. **Latency transports as a RATIO, never as an absolute.** The sweep runs on MPS; the energy
     model is AGX. So L_agx(r) = L_agx(dense) * L_mps(r) / L_mps(dense), the project's standing
     rule (CLAUDE.md: absolute numbers do not transfer, ratios do).
  2. **Sparsity is FAKE in our harness, so this UNDERSTATES rank.** We zero weights but still run
     dense matmuls, so L_mps(r=0) is the dense cost, not the ~2x-faster Ampere 2:4 sparse-kernel
     cost. Real 2:4 kernels would make every cell cheaper and shift the optimum toward HIGHER rank.
     The composed frontier is therefore conservative in a known direction.
  3. **The delay penalty is applied MULTIPLICATIVELY**, p(r, d) = p_measured(r, d=0) *
     success_rate(d)/success_rate(2), i.e. the knob's accuracy and the delay's accuracy cost are
     assumed separable. `analysis/staleness_split.py` showed staleness itself is NOT separable at
     large d -- the (d=9, T_a=20) cell collapsed to 6% where neither knob alone predicted it -- so
     this assumption is known to fail somewhere. It is used because measuring the full rank x delay
     grid is 5x the episodes, and it is flagged wherever the implied d exceeds 8.
  4. **The arm model's quiescent constant is a datasheet guess** contributing 58% of arm energy
     (checkpoint B4), so absolute joules are not quotable. Rankings are.
  5. **n=1 per power cell, replicate floor 0.024 W.** Claim magnitude, never argmin: a margin under
     the floor is a tie, and the grader says so.

RUN: python3 analysis/gluestick_sweep.py sim/results/gluestick_sweep.csv
"""

import collections
import csv
import statistics
import sys
from math import comb, sqrt

from e_succ_frontier import (E_ARM_FAIL_J, E_ARM_OK_J, STEPS_FAIL, STEPS_OK, SUCCESS_N,
                             success_rate)
from slack_value import cells as power_cells

DT_MS = 50.0
TA = 10
LAT_SPAN_GATE_MS = 10.0   # G-2: a fifth of one control tick
FLOOR_J = 0.024 * 8       # the 0.024 W replicate floor over one 8-chunk successful attempt
D_REF = 2                 # the lowest measured delay point; the multiplier is relative to it


def mcnemar(a, b):
    eps = sorted(set(a) & set(b))
    ab = sum(1 for e in eps if a[e] and not b[e])
    ba = sum(1 for e in eps if b[e] and not a[e])
    n, k = ab + ba, min(ab, ba)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return p, ab, ba


def wilson(k, n, z=1.96):
    if not n:
        return 0.0, 1.0
    p, den = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def load(path):
    """rank -> ({episode: success}, [latencies]). rank None is the dense reference."""
    succ, lats = collections.defaultdict(dict), collections.defaultdict(list)
    for r in csv.DictReader(open(path)):
        tag = r["compress"]
        if tag == "dense":
            rank = None
        elif "r" in tag.split("sp")[-1]:
            rank = int(tag.rsplit("r", 1)[1])
        elif tag.startswith("sp"):
            # The runner emits `--rank 0` as a bare `sp2:4` tag, because the rank suffix is dropped
            # when rank is falsy. That cell IS the rank-0 endpoint -- the pruned model with no
            # correction -- and G-1 cannot be graded without it.
            rank = 0
        else:
            continue                        # a quantization cell: not part of this sweep
        succ[rank][int(r["episode"])] = int(r["success"])
        if r["lat_med_ms"]:
            lats[rank].append(float(r["lat_med_ms"]))
    return dict(succ), {k: statistics.median(v) for k, v in lats.items() if v}


def main(path, power_path="results/smolvla_feasibility.csv"):
    succ, lat = load(path)
    if not succ:
        print(f"no GLUESTICK rows in {path}")
        return
    ranks = sorted((r for r in succ if r is not None))
    rate = {r: sum(v.values()) / len(v) for r, v in succ.items()}

    print("GLUESTICK rank sweep, libero_spatial[0], 2:4 sparsity, d=0, K=1, T_a=10, paired "
          "initial states\n")
    print(f"  {'rank':>6} {'success':>9} {'rate':>6} {'95% Wilson':>16} {'L_med ms':>9} "
          f"{'vs rank 0':>18} {'vs dense':>18}")
    for r in ([None] + ranks if None in succ else ranks):
        v = succ[r]
        k, n = sum(v.values()), len(v)
        lo, hi = wilson(k, n)
        label = "dense" if r is None else str(r)
        def cmp(other):
            if other not in succ or other == r:
                return "(reference)"
            p, ab, ba = mcnemar(succ[other], v)
            return f"{ab}-{ba} disc, p={p:.4f}" + ("*" if p < 0.05 else " ")
        print(f"  {label:>6} {str(k) + '/' + str(n):>9} {100 * k / n:>5.0f}% "
              f"[{100 * lo:>5.1f},{100 * hi:>5.1f}] {lat.get(r, float('nan')):>9.1f} "
              f"{cmp(0):>18} {cmp(None):>18}")

    if 0 not in rate:
        print("\n  no rank=0 cell -- G-1 needs the pruned endpoint. Cannot grade.")
        return
    lo_end = rate[0]
    hi_end = rate.get(None)

    # ---- G-1 ---------------------------------------------------------------------------------
    print(f"\n  G-1 INTERPOLATES: monotone in rank, with at least one cell strictly between the "
          f"pruned\n      endpoint ({100 * lo_end:.0f}%) and dense"
          f"{f' ({100 * hi_end:.0f}%)' if hi_end is not None else ' (not measured)'}?")
    seq = ranks
    bad = [(a, b) for a, b in zip(seq, seq[1:]) if rate[a] - rate[b] > 0.20]
    print(f"      {' -> '.join(f'r{r}:{100 * rate[r]:.0f}%' for r in seq)}")
    top = hi_end if hi_end is not None else max(rate[r] for r in ranks)
    mid = [r for r in ranks if lo_end + 0.05 < rate[r] < top - 0.05]
    if bad:
        print(f"      -> G-1 FAIL: reversal(s) {bad} beyond the n={SUCCESS_N} noise floor. Rank "
              f"does not order\n         the operating points, so it cannot index a frontier.")
    elif not mid:
        same = "already dense" if lo_end > top - 0.05 else "still at the pruned floor"
        print(f"      -> G-1 FAIL: every rank is {same}, so there is no intermediate operating "
              f"point.\n         Rank is a switch here, not a dial. Re-sweep at finer ranks around "
              f"the jump before\n         concluding the knob has no middle.")
    else:
        print(f"      intermediate ranks: "
              f"{', '.join(f'r{r} ({100 * rate[r]:.0f}%)' for r in mid)}")
        print(f"      -> G-1 PASS. Rank is a genuine dial between a 0% and a ~{100 * top:.0f}% "
              f"model. This is the\n         project's first NON-DEGENERATE algorithmic knob on "
              f"LIBERO, after K, T_a, resolution,\n         VLM depth and demo multimodality all "
              f"came back flat.")

    # ---- G-2 ---------------------------------------------------------------------------------
    print(f"\n  G-2 COSTS LATENCY: does the correction actually show up in measured latency?")
    have = [r for r in ranks if r in lat]
    if len(have) < 2:
        print("      too few latency measurements to grade")
    else:
        span = lat[have[-1]] - lat[have[0]]
        mono = all(lat[b] >= lat[a] - 1.0 for a, b in zip(have, have[1:]))
        print(f"      {' -> '.join(f'r{r}:{lat[r]:.1f}ms' for r in have)}   "
              f"span {span:+.1f} ms over {len(have)} ranks")
        if span >= LAT_SPAN_GATE_MS and mono:
            print(f"      -> G-2 PASS: rank costs {span:.1f} ms from end to end, "
                  f"{span / DT_MS:.2f} of one {DT_MS:.0f} ms\n         control tick, monotonically. "
                  f"Rank is a real cost knob here and not only an accuracy knob.")
        elif span < LAT_SPAN_GATE_MS:
            print(f"      -> G-2 FAIL: {span:.1f} ms span is under the {LAT_SPAN_GATE_MS:.0f} ms "
                  f"gate. The correction is\n         effectively FREE at these ranks, so there is "
                  f"no trade and the largest rank simply\n         wins. Report that -- it is a "
                  f"clean answer, and it also means the paper's rank 500\n         was not costing "
                  f"them anything they needed to justify.")
        else:
            print(f"      -> G-2 FAIL: latency is not monotone in rank, so the measurement is "
                  f"dominated by MPS\n         drift rather than by the correction. Re-measure "
                  f"round-robin as `sim/knob_screen.py` does.")

    # ---- G-3 ---------------------------------------------------------------------------------
    print(f"\n  G-3 INTERIOR OPTIMUM -- composed E_succ, NOT measured. Assumptions in the module "
          f"docstring;\n      the two that matter: MPS latency transports as a RATIO only, and the "
          f"delay penalty is\n      applied multiplicatively, which the staleness split showed "
          f"fails at large d.")
    if hi_end is None or None not in lat:
        print("      needs the dense cell for the latency ratio and the success anchor. Not graded.")
        return
    try:
        states = power_cells(power_path)
    except OSError:
        print(f"      cannot read {power_path}; not graded")
        return
    base = min(states, key=lambda s: s["lat"])
    print(f"      AGX anchor: {base['tag']} {base['dtype']}, L={base['lat']:.1f} ms, "
          f"P_busy={base['busy']:.2f} W, P_idle={base['idle']:.2f} W")
    print(f"\n      {'rank':>6} {'L_mps':>8} {'ratio':>6} {'L_agx':>8} {'d':>3} {'p(d=0)':>7} "
          f"{'p(d)':>6} {'E_succ J':>9}  note")
    rows = []
    for r in ranks:
        if r not in lat:
            continue
        ratio = lat[r] / lat[None]
        l_agx = base["lat"] * ratio
        d = int(-(-l_agx // DT_MS))
        p = rate[r] * success_rate(d) / success_rate(D_REF)
        period = TA * DT_MS
        active = min(l_agx, period)
        e_chunk = (base["busy"] * active + base["idle"] * max(0.0, period - l_agx)) / 1000.0
        if l_agx > period:
            e_chunk += base["busy"] * (l_agx - period) / 1000.0
        ok, fail = -(-STEPS_OK // TA), -(-STEPS_FAIL // TA)
        att = p * (E_ARM_OK_J + e_chunk * ok) + (1 - p) * (E_ARM_FAIL_J + e_chunk * fail)
        es = att / p if p else float("inf")
        note = "d>8: multiplicative penalty is out of validated range" if d > 8 else ""
        rows.append((r, es, d))
        print(f"      {r:>6} {lat[r]:>8.1f} {ratio:>6.3f} {l_agx:>8.1f} {d:>3} "
              f"{100 * rate[r]:>6.0f}% {100 * p:>5.0f}% {es:>9.0f}  {note}")
    if len(rows) < 3:
        print("      fewer than 3 priced ranks; an interior optimum is not definable. Not graded.")
        return
    rows.sort(key=lambda t: t[1])
    best, second = rows[0], rows[1]
    interior = best[0] not in (ranks[0], ranks[-1])
    margin = second[1] - best[1]
    print(f"\n      best rank {best[0]} at {best[1]:.0f} J; next is rank {second[0]} at "
          f"{second[1]:.0f} J (margin {margin:.1f} J vs a {FLOOR_J:.2f} J floor)")
    if margin < FLOOR_J:
        print(f"      -> G-3 TIE: the margin is under the replicate floor, so the argmin is not "
              f"resolved.\n         Report the E_succ MAGNITUDE across ranks and refuse to name a "
              f"winner, per the standing rule.")
    elif interior:
        print(f"      -> G-3 PASS: the optimum is INTERIOR (rank {best[0]}, neither {ranks[0]} nor "
              f"{ranks[-1]}).\n         An algorithmic knob whose best setting is a genuine trade "
              f"between accuracy and delay --\n         so joint tuning beats tuning either axis "
              f"alone, and H1 is supported for the first time\n         in this project. It is a "
              f"COMPOSITION: the claim to publish is 'the frontier has an\n         interior "
              f"optimum', and the measurement that would confirm it is the rank x delay grid.")
    else:
        end = "pruned" if best[0] == ranks[0] else "largest"
        print(f"      -> G-3 FAIL: the optimum sits at the {end} end (rank {best[0]}), so there is "
              f"no trade to\n         exploit and rank should simply be set to that end. H1 stays "
              f"unsupported. This is the\n         fifth knob to come back degenerate, which makes "
              f"the negative a statement about this\n         policy and benchmark rather than "
              f"about knob choice.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sim/results/gluestick_sweep.csv",
         sys.argv[2] if len(sys.argv) > 2 else "results/smolvla_feasibility.csv")
