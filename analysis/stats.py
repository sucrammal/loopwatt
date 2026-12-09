r"""The two statistics every gate in this project depends on, in one place.

WHY THIS FILE EXISTS. `mcnemar` had been copy-pasted into 7 analysis scripts and `wilson` into 7,
and the copies had drifted into 3 and 4 textually distinct implementations. That is how a project
ends up with two p-values for the same comparison and no way to tell which is published. Before
consolidating, every copy was run against every other on a grid of inputs:

  * **mcnemar: all 7 copies agreed on all 11 cases**, so the textual drift was cosmetic (naming,
    statement order) and NO published p-value was ever affected. The consolidation is behaviour-
    preserving, and the grader outputs were diffed byte-for-byte before and after to prove it.
  * **wilson: 6 of 7 agreed exactly.** The one outlier, `ladder_report.py`, returns PERCENTAGES
    where every other copy returns FRACTIONS. Its own call site is consistent with itself, so its
    numbers are right; it is simply a different convention, and it is also one of the three scripts
    nothing in the repo calls. It is left alone rather than silently rescaled.

**This module returns FRACTIONS in [0, 1], never percentages.** Callers multiply by 100 for display.
That is the convention 6 of the 7 copies used and the one every committed result was computed with.

WHY EXACT McNEMAR AND NOT CHI-SQUARED. n is 20-50 and the discordant counts are often under 10, so
the asymptotic chi-squared approximation is not usable. The exact test sums the binomial tail
directly, which is what makes an 8-1 split resolvable (p=0.0391) at n=50 when the unpaired Wilson
half-width at that n is +/-14 points and separates almost nothing.

WHY PAIRING IS LICENSED AT ALL. `episode_index` selects the initial state, so every cell in one run
sees the same initial states and only the sampling noise is redrawn. Pairing is on the initial
condition, NOT on the rollout -- the arms diverge immediately after step 0.
"""

from math import comb, sqrt


def mcnemar(a, b):
    """Exact two-sided paired test over the episodes both cells ran.

    `a`, `b` are {episode_index: 0|1}. Returns (p, a_only, b_only, n_shared) -- the discordant
    counts are returned because a p-value without them is unreadable: 15-5 and 1-1 can both be
    "unresolved" and they mean very different things.
    """
    eps = sorted(set(a) & set(b))
    ab = sum(1 for e in eps if a[e] and not b[e])
    ba = sum(1 for e in eps if b[e] and not a[e])
    n, k = ab + ba, min(ab, ba)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return p, ab, ba, len(eps)


def wilson(k, n, z=1.96):
    """Wilson score interval for k successes in n, as FRACTIONS. Returns (lo, hi).

    Wilson and not Wald: at the rates this project measures (0/20 and 50/50 both occur) Wald gives
    a zero-width interval at the boundary, which reads as certainty where there is none.
    """
    if not n:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)
