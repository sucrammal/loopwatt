r"""Grade the weight-space compression screen: is sparsity a DIAL or a KILL SWITCH?

THE ONE QUESTION. This project's framework ranks operating points on an energy-per-success
frontier, and a frontier needs a knob with INTERMEDIATE settings. Three knobs have now failed that
test by being flat -- K (+0.28%), T_a (flat 10..40, p=0.65), demo multimodality (0/50 branch). The
"Don't Run with Scissors" result (OpenVLA on LIBERO-Spatial: 85.2% dense, 0.0% at 50% 2:4) says
weight-space compression has the opposite problem: ~85 points of dynamic range, but possibly all of
it spent in one step. Their Table 2 reports only the single 50% 2:4 point, so the SHAPE of the
curve between dense and collapse is not in the paper. That shape is what this grades.

  a RAMP  -> intermediate operating points exist, and the sparsity x delay experiment (H1) is on
  a CLIFF -> compression is a kill switch; after K and T_a this becomes a defensible negative
             result about the BENCHMARK, not about any one knob

WHY PAIRED. Every cell runs the same 20 initial states at one seed, so cell-to-cell comparisons use
exact McNemar on the discordant episodes rather than two independent rates. At n=20 an unpaired
Wilson half-width is about +/-20 points and almost nothing would separate.

WHAT THIS CANNOT SEE.
  1. **No energy.** Unstructured sparsity and `--wbits` fake quantization change no runtime cost on
     this hardware (sim/compress.py). Every number here is accuracy. The energy axis needs 2:4
     sparse kernels on Ampere or real int matmul; neither is wired, so no E_succ is computed and
     none should be quoted from this file.
  2. **One task, one seed, n=20.** Inherits B3. The second-task result showed the delay curve's
     knee moves between tasks, so the sparsity knee may move too.
  3. **Magnitude pruning only.** Wanda scores by activation statistics and is stronger; the paper
     found both collapse to 0.0%, so magnitude is a fair screen, but a magnitude cliff does not
     prove a Wanda cliff at the same level.
  4. **No GLUESTICK.** The paper's recovery method (low-rank SVD correction of the dense-minus-
     pruned gap) restores roughly half the lost success. If this screen finds a cliff, GLUESTICK is
     the obvious way to manufacture the intermediate points that the cliff denies -- and its rank
     is itself a continuous knob.

RUN: python3 analysis/compress_screen.py sim/results/compress_screen.csv
"""

import collections
import csv
import sys
from math import comb, sqrt

G_LO, G_HI = 0.10, 0.90   # G-A band, as fractions of the DENSE rate
KNEE_FRAC = 0.50          # G-C: the largest sparsity holding this share of dense success


def mcnemar(a, b):
    """Exact two-sided paired test. a, b are {episode: 0|1}."""
    eps = sorted(set(a) & set(b))
    ab = sum(1 for e in eps if a[e] and not b[e])
    ba = sum(1 for e in eps if b[e] and not a[e])
    n, k = ab + ba, min(ab, ba)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return p, ab, ba, len(eps)


def wilson(k, n, z=1.96):
    if not n:
        return 0.0, 1.0
    p, den = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def order(tag):
    """Sort key: dense, then unstructured sparsity ascending, then 2:4, then wbits descending."""
    if tag == "dense":
        return (0, 0.0)
    if tag.startswith("sp2:4"):
        return (2, 0.0)
    if tag.startswith("sp"):
        return (1, float(tag[2:]))
    return (3, -float(tag[1:]))       # w8, w6, w4 -> descending bits


def load(path):
    out = collections.defaultdict(dict)
    for r in csv.DictReader(open(path)):
        if r["k"] != "1" or r["ta"] != "10":
            continue
        out[r["compress"]][int(r["episode"])] = int(r["success"])
    return dict(out)


def main(path):
    cells = load(path)
    if "dense" not in cells:
        print(f"no dense reference row in {path} -- every gate is relative to it, cannot grade")
        return
    dense = cells["dense"]
    dk, dn = sum(dense.values()), len(dense)
    if not dk:
        print(f"dense scored 0/{dn}: there is no dynamic range to measure against. Stop here.")
        return
    drate = dk / dn

    tags = sorted(cells, key=order)
    print(f"Weight-space compression screen, libero_spatial[0], d=0, K=1, T_a=10, paired "
          f"initial states\n")
    print(f"  {'knob':<12} {'success':>9} {'rate':>6} {'95% Wilson':>16} {'% of dense':>11} "
          f"{'vs dense':>18}")
    rates = {}
    for t in tags:
        v = cells[t]
        k, n = sum(v.values()), len(v)
        lo, hi = wilson(k, n)
        rates[t] = k / n
        if t == "dense":
            cmp = "(reference)"
        else:
            p, ab, ba, _ = mcnemar(dense, v)
            cmp = f"{ab}-{ba} disc, p={p:.4f}" + ("*" if p < 0.05 else " ")
        print(f"  {t:<12} {str(k) + '/' + str(n):>9} {100 * k / n:>5.0f}% "
              f"[{100 * lo:>5.1f},{100 * hi:>5.1f}] {100 * k / n / drate:>10.0f}% {cmp:>18}")

    # ---- G-A ---------------------------------------------------------------------------------
    print(f"\n  G-A NON-DEGENERATE: any cell strictly between {100 * G_LO:.0f}% and "
          f"{100 * G_HI:.0f}% of the dense rate ({100 * drate:.0f}%)?")
    mid = [t for t in tags if t != "dense" and G_LO < rates[t] / drate < G_HI]
    if mid:
        print(f"    intermediate cells: {', '.join(f'{t} ({100 * rates[t]:.0f}%)' for t in mid)}")
        print(f"    -> G-A PASS. Compression is a DIAL, not a kill switch: there are usable "
              f"operating points\n       between dense and collapse. This is the first knob in the "
              f"project with real dynamic range,\n       so run the sparsity x delay grid -- if the "
              f"delay tolerance changes with sparsity, the\n       E_succ-optimal power state moves "
              f"with an algorithmic knob and H1 is finally supported.")
    else:
        print(f"    no cell lands in the band.")
        print(f"    -> G-A FAIL. Compression is a CLIFF. Report it as such: SmolVLA on LIBERO "
              f"admits no graded\n       weight-space knob either, which together with K (+0.28%), "
              f"T_a (flat, p=0.65) and the\n       0/50 demo-branching result makes the negative a "
              f"statement about the BENCHMARK rather than\n       about four unlucky knobs. The one "
              f"route left to manufacture intermediate points is\n       GLUESTICK's rank "
              f"parameter, which interpolates dense-to-pruned continuously by construction.")

    # ---- G-B ---------------------------------------------------------------------------------
    print(f"\n  G-B MONOTONE in sparsity (ties allowed; only reversals > 20 points count at n={dn}):")
    sp = [t for t in tags if t.startswith("sp") and not t.startswith("sp2:4")]
    seq = ["dense"] + sp
    bad = [(a, b) for a, b in zip(seq, seq[1:]) if rates[b] - rates[a] > 0.20]
    print(f"    {' -> '.join(f'{t}:{100 * rates[t]:.0f}%' for t in seq)}")
    if bad:
        print(f"    -> G-B FAIL: reversal(s) {bad}. The knob is not ordered, so it cannot index an\n"
              f"       operating-point frontier even where it has range.")
    else:
        print(f"    -> G-B PASS: success never rises by more than the noise floor as sparsity "
              f"grows.")

    # ---- G-C ---------------------------------------------------------------------------------
    print(f"\n  G-C WHERE IS THE KNEE -- largest sparsity holding >= {100 * KNEE_FRAC:.0f}% of "
          f"dense success:")
    held = [t for t in sp if rates[t] / drate >= KNEE_FRAC]
    if held:
        best = max(held, key=order)
        print(f"    {best} at {100 * rates[best]:.0f}% ({100 * rates[best] / drate:.0f}% of dense). "
              f"A scheduler would sit here.")
    else:
        print(f"    none -- even the mildest sparsity tested drops below half of dense. The knee is "
              f"BELOW\n    the lowest level in the grid; re-screen at finer steps before concluding "
              f"anything about shape.")
    print(f"    (The paper reports only the single 50% 2:4 point, so this curve's shape is not in "
          f"it.)")

    # ---- quantization, reported beside but graded separately ----------------------------------
    wb = [t for t in tags if t.startswith("w")]
    if wb:
        print(f"\n  QUANTIZATION (fake, weight-only, per-output-channel symmetric):")
        print(f"    {' -> '.join(f'{t}:{100 * rates[t]:.0f}%' for t in ['dense'] + wb)}")
        survive = [t for t in wb if rates[t] / drate >= G_HI]
        print(f"    bits that cost < {100 - 100 * G_HI:.0f}% of dense: "
              f"{', '.join(survive) if survive else 'none'}. ActTune runs W4A8/W4A4 and reports "
              f"97-98%\n    success, i.e. a knob tuned to be degenerate on purpose -- if 4-bit "
              f"survives here too, that\n    corroborates them and confirms quantization is the "
              f"WRONG place to look for dynamic range.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sim/results/compress_screen.csv")
