r"""B4: which "unresolved" cells are UNDERPOWERED, and which of those would change a recommendation?

WHY THIS EXISTS. `analysis/ta_harden.py` measured that a 14-point success gap fails to resolve at
n=50 (p=0.1185) and resolves only when two seeds pool to n=100. So every "unresolved" cell in this
repo at n<=50 means UNDERPOWERED, not NO EFFECT, and several of the project's negatives are weaker
than they read. That is bottleneck B4.

THE GATE, pre-stated: produce the list of cells where a resolved result would change a
RECOMMENDATION. If that list is empty, the conclusions are robust to B4 and the project stops
buying episodes. If it has entries, those are the only places more episodes are worth paying for.

WHAT "CHANGE A RECOMMENDATION" MEANS HERE. Not "change a p-value" -- change what we would tell
someone to ship, or change a claim that appears in the write-up. A contrast whose two arms lead to
the same decision either way is not worth more episodes however unresolved it is, and saying so is
the point of this audit.

WHAT THIS CANNOT SEE. It judges decision-relevance by the point estimate's DIRECTION. A cell whose
point estimate favours the thing we already recommend is marked safe, which is correct for the
decision but hides the possibility that the true effect is larger than measured and the
recommendation is under-stated. It also cannot see effects absent from the data entirely.

RUN: python3 analysis/b4_power_audit.py
"""

import collections
import csv
import glob
import sys

sys.path.insert(0, "analysis")
from stats import mcnemar, wilson   # noqa: E402


def cells(pred, key, files=None):
    """{key: {episode: success}} over the rollout CSVs, filtered by `pred`."""
    out = collections.defaultdict(dict)
    for f in files or glob.glob("sim/results/*.csv"):
        try:
            rows = list(csv.DictReader(open(f)))
        except OSError:
            continue
        for r in rows:
            try:
                if not pred(r):
                    continue
                out[key(r)][(f, int(r["episode"]))] = int(r["success"])
            except (KeyError, ValueError, TypeError):
                continue
    return out


def contrast(a, b):
    """Paired where episodes are shared, else unpaired rates. Returns a dict for reporting."""
    shared = set(a) & set(b)
    ra = 100 * sum(a.values()) / len(a) if a else float("nan")
    rb = 100 * sum(b.values()) / len(b) if b else float("nan")
    if len(shared) >= 10:
        p, ab, ba, n = mcnemar({k: a[k] for k in shared}, {k: b[k] for k in shared})
        return dict(ra=ra, rb=rb, na=len(a), nb=len(b), p=p, disc=f"{ab}-{ba}",
                    paired=True, n=n)
    return dict(ra=ra, rb=rb, na=len(a), nb=len(b), p=float("nan"), disc="-",
                paired=False, n=0)


def main():
    SP = lambda r: (r.get("suite") == "libero_spatial" and r.get("task_id") == "0"      # noqa: E731
                    and r.get("rtc") == "guided" and r.get("k") == "1"
                    and r.get("compress", "dense") in ("dense", ""))

    # --- the contrasts that carry a recommendation -------------------------------------------
    ta = cells(lambda r: SP(r) and int(r["d"]) == 4, lambda r: int(r["ta"]))
    dly = cells(lambda r: SP(r) and int(r["ta"]) in (10, 20), lambda r: int(r["d"]))

    rows = []

    c = contrast(ta.get(20, {}), ta.get(30, {}))
    rows.append(("T_a=20 vs T_a=30 at d=4", c,
                 "NO", "T_a=20 scored higher AND cost less energy (292 vs 403 J). Resolving would "
                 "confirm 20, not unseat it; 30 would have to win on BOTH axes to change the ship "
                 "recommendation, and it already lost one."))

    c = contrast(ta.get(20, {}), ta.get(40, {}))
    rows.append(("T_a=20 vs T_a=40 at d=4", c,
                 "NO", "same shape: T_a=40 is 18 points behind (60% vs 78%, p=0.0636) and costs "
                 "more per success. The direction already favours the recommendation."))

    c = contrast(dly.get(2, {}), dly.get(0, {}))
    rows.append(("d=2 vs d=0 (is d=2 at the accuracy ceiling?)", c,
                 "YES", "**THIS ONE MATTERS.** The claim that a faster kernel buys nothing rests on "
                 "d=2 already saturating accuracy. The point estimate supports it (d=0 is no better), "
                 "but it is unpaired across files and unresolved. If d=0 were truly better than d=2, "
                 "sub-50 ms inference would buy success and the 3.1% compute ceiling would be wrong."))

    print(__doc__.split("RUN:")[0].strip().split("\n\n")[0])
    print("\n  Every contrast below is on libero_spatial[0], dense, K=1.\n")
    print(f"  {'contrast':<44} {'arm A':>8} {'arm B':>8} {'disc':>7} {'p':>8} {'paired':>7}")
    for name, c, _, _ in rows:
        pp = f"{c['p']:.4f}" if c["p"] == c["p"] else "-"
        print(f"  {name:<44} {c['ra']:>7.0f}% {c['rb']:>7.0f}% {c['disc']:>7} {pp:>8} "
              f"{'yes' if c['paired'] else 'NO':>7}   (n={c['na']},{c['nb']})")

    print("\n  --- THE GATE: would a resolved result change a RECOMMENDATION?\n")
    live = [(n, c, why) for n, c, verdict, why in rows if verdict == "YES"]
    for name, c, verdict, why in rows:
        print(f"  [{verdict:>3}] {name}")
        for line in (why[i:i + 92] for i in range(0, len(why), 92)):
            print(f"        {line}")
        print()

    if not live:
        print("  -> GATE PASS, list empty. Conclusions robust to B4; stop buying episodes.")
    else:
        print(f"  -> GATE: {len(live)} cell(s) where resolving WOULD change a recommendation.")
        print("     Those are the only places more episodes are worth paying for:")
        for name, c, _ in live:
            need = "pair it within one run at n=50" if not c["paired"] else "a second seed to n=100"
            print(f"       * {name}  ->  {need}")

    # --- the claims that B4 weakens without changing a decision ------------------------------
    print("\n  --- WEAKENED CLAIMS (no decision changes, but the write-up must soften):")
    print("      B3 task distribution: 0 of 10 slopes resolved at n=20, so its IQR [-1.6, 2.8] is an")
    print("      UPPER BOUND on the spread. The honest sentence is 'delay tolerance spans at least")
    print("      1.5 to 11.5 pts/tick on three tasks measured at n=50, and is underpowered across ten")
    print("      at n=20' -- not 'varies ~8x across LIBERO'.")
    print("      K sweep (analysis/libero_gate.py): n=10 per cell, K=1 90% vs K=10 70%, p=0.6250.")
    print("      Below the n=50 floor entirely; it cannot support 'K is flat', only 'K is untested'.")


if __name__ == "__main__":
    main()
