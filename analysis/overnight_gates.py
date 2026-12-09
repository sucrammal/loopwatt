r"""Grade the overnight queue: the B4 ceiling cell, the H5 length control, the H1 confirmation.

Three runs, three pre-stated gates, graded independently so a missing file never blocks the others.
Every gate below was written BEFORE its run finished; none may be moved afterwards.

READ EVERY "UNRESOLVED" AS "UNDERPOWERED". `analysis/ta_harden.py` measured a 14-point gap failing
to resolve at n=50 (p=0.1185) and resolving only when two seeds pooled to n=100. At n=50 this design
sees cliffs, not slopes.

RUN: python3 analysis/overnight_gates.py
"""

import collections
import csv
import math
import os
import sys

sys.path.insert(0, "analysis")
from stats import mcnemar, wilson   # noqa: E402

DT = 50.0
R = "sim/results/"


def load(path, pred=lambda r: True, key=lambda r: int(r["d"])):
    out = collections.defaultdict(dict)
    if not os.path.exists(path):
        return None
    for r in csv.DictReader(open(path)):
        try:
            if r.get("rtc") != "guided" or not pred(r):
                continue
            out[key(r)][int(r["episode"])] = int(r["success"])
        except (KeyError, ValueError, TypeError):
            continue
    return dict(out)


def rate(v):
    return 100 * sum(v.values()) / len(v) if v else float("nan")


def line(lbl, v):
    if not v:
        print(f"    {lbl:<34} (no data)")
        return
    k, n = sum(v.values()), len(v)
    lo, hi = wilson(k, n)
    print(f"    {lbl:<34} {k:>3}/{n:<3} {100 * k / n:>5.1f}%  [{100 * lo:>5.1f},{100 * hi:>5.1f}]")


def paired(a, b):
    sh = set(a) & set(b)
    if len(sh) < 10:
        return None
    return mcnemar({k: a[k] for k in sh}, {k: b[k] for k in sh})


def hdr(t, n):
    print(f"\n{'=' * 94}\n{t}\n  {n}\n{'=' * 94}")


# ---------------------------------------------------------------------------------------------
def gate_b4():
    hdr("B4 CEILING CELL -- does d=2 already saturate accuracy?",
        "The claim that no kernel is worth writing rests on this. The compute-side budget was priced "
        "at\n  3.1% of E_succ (free compute, L->0) PRECISELY BECAUSE faster inference buys no "
        "success. If d=0\n  genuinely beats d=2, sub-50 ms inference buys success and that ceiling "
        "is wrong.")
    c = load(R + "d0_pair.csv", lambda r: int(r["ta"]) == 20)
    if c is None:
        print("    not yet run")
        return
    for d in sorted(c):
        line(f"d={d} ({d * DT:.0f} ms)", c[d])
    m = paired(c.get(2, {}), c.get(0, {}))
    if not m:
        print("    not enough shared episodes to pair")
        return
    p, ab, ba, n = m
    delta = rate(c[0]) - rate(c[2])
    print(f"\n    d=0 vs d=2, paired on {n} shared initial states: {ab}-{ba} discordant, p={p:.4f}")
    print(f"    d=0 is {delta:+.1f} points vs d=2")
    if p < 0.05 and delta > 0:
        print("    -> GATE FAIL. d=0 RESOLVES BETTER than d=2, so d=2 is NOT at the accuracy ceiling.\n"
              "       Faster inference does buy success, the 3.1% compute-side ceiling is WRONG, and\n"
              "       kernel/quantization work has to be re-priced with the success term included.")
    elif delta <= 0 or p >= 0.05:
        print("    -> GATE PASS. d=0 is not better than d=2 at n=50 paired, so d=2 sits at the\n"
              "       accuracy ceiling and a faster kernel buys ENERGY ONLY. The 3.1% ceiling stands,\n"
              "       and with it the recommendation not to write one.")


# ---------------------------------------------------------------------------------------------
def gate_h5():
    hdr("H5 LENGTH CONTROL -- is the delay slope about task structure, or episode length?",
        "The pushing task loses 11.5 pts/tick against 1.5-2.5 for grasping tasks, which refuted\n"
        "  'delay intolerance tracks grasp precision'. The live confound: the pushing task runs ~125\n"
        "  steps against spatial[0]'s ~80. libero_10[3] runs ~360 steps WITH THE OBJECT HELD "
        "THROUGHOUT,\n  so it breaks the tie. Gate copied verbatim from docs/checkpoint_2026-12-09.md.")
    c = load(R + "h5_longgrasp.csv", lambda r: int(r["ta"]) == 20)
    mm = load(R + "multimodal.csv",
              lambda r: int(r["task_id"]) == 3 and int(r["k"]) == 1 and int(r["ta"]) == 20)
    if c is None:
        print("    not yet run")
        return
    curve = dict(c)
    if mm and 2 in mm:
        curve[2] = mm[2]          # the d=2 arm comes from the multimodal control, same seed
    for d in sorted(curve):
        line(f"d={d} ({d * DT:.0f} ms)", curve[d])
    if 4 not in curve or 8 not in curve:
        print("    need both d=4 and d=8 to grade")
        return
    sl = (rate(curve[4]) - rate(curve[8])) / 4
    m = paired(curve[4], curve[8])
    print(f"\n    d=4..8 slope: {sl:+.1f} pts/tick"
          + (f"   ({m[1]}-{m[2]} discordant, p={m[0]:.4f})" if m else ""))
    print(f"    references: libero_goal[5] (pushing, ~125 steps) 11.5 | libero_spatial[0] "
          f"(~80 steps) 2.5 | libero_object[0] 1.5")
    if sl <= 5.0:
        print("    -> H5 SURVIVES. The longest episodes in the project stay grasper-like, so episode\n"
              "       LENGTH is not the driver. Delay tolerance tracks how continuously the task\n"
              "       couples action error into object state -- held objects are forgiving, pushed\n"
              "       ones are not. This is the project's mechanism finding.")
    elif sl >= 9.0:
        print("    -> H5 REFUTED, and the replacement is BETTER. The slope tracks EPISODE LENGTH, not\n"
              "       coupling. That makes delay tolerance predictable from a quantity measurable\n"
              "       WITHOUT running the policy, which is more useful than the hypothesis it kills.")
    else:
        print(f"    -> UNDETERMINED ({sl:+.1f} is between 5.0 and 9.0). Claim NO mechanism. The gate\n"
              f"       was set before the run and this is the outcome it reserved for 'do not guess'.")


# ---------------------------------------------------------------------------------------------
def gate_h1():
    hdr("H1 CONFIRMATION -- is the decoupling gap +0.5% or +48.9%?",
        "e_succ_frontier.py shipped a success curve that reproduces from no CSV and is 9 points\n"
        "  optimistic at d=4 (74% claimed vs 110/170 = 65% measured). That error made the d=2 and d=4\n"
        "  power states a near-tie, and the tie is where '+0.4% decoupling gap' came from. On the\n"
        "  measured curve the gap is +48.9%. The reversal rests on d=2 at T_a=10 = 16/20, n=20 --\n"
        "  below the floor this project measured. This run replaces that arm with n=50, paired.")
    c = load(R + "h1_confirm.csv", lambda r: int(r["ta"]) == 10)
    if c is None:
        print("    not yet run")
        return
    for d in sorted(c):
        line(f"d={d} ({d * DT:.0f} ms)", c[d])
    if 2 not in c or 4 not in c:
        print("    need both arms to grade")
        return
    r2, r4 = rate(c[2]), rate(c[4])
    print(f"\n    G-1 does the d=2 arm replicate in [70, 90]%?  measured {r2:.1f}%  "
          f"-> {'PASS' if 70 <= r2 <= 90 else 'FAIL'}")
    if not 70 <= r2 <= 90:
        print("        The arm that carries the result did not replicate. Before interpreting the gap,\n"
              "        check whether the provisional 80% (16/20) was the outlier or this run is.")
    m = paired(c[4], c[2])
    if not m:
        print("    not enough shared episodes to pair")
        return
    p, ab, ba, n = m
    print(f"    G-2 d=2 vs d=4, paired on {n} shared states: {ab}-{ba} discordant, p={p:.4f}, "
          f"d=2 is {r2 - r4:+.1f} pts")
    if r2 < r4:
        print("    -> G-3 TRIPPED: d=2 came back BELOW d=4. That is a plumbing problem, not an H1\n"
              "       result. Check mean_staleness and chunk_d in the CSV before interpreting.")
        return
    if p < 0.05:
        print("    -> G-2 PASS. The success difference between the d=2 and d=4 operating points is\n"
              "       REAL, so the decoupling gap is real: tuning for energy-per-chunk picks the\n"
              "       slower state and pays for it in failed attempts. H1 -- the hypothesis the whole\n"
              "       project is built on -- is SUPPORTED and large, and yesterday's '+0.4%, not worth\n"
              "       a paper' verdict is reversed.")
    else:
        print("    -> G-2 FAIL (underpowered, not absent). The honest write-up is that the gap lies\n"
              "       'between +0.5% and +49%, depending on a success curve we cannot pin down', which\n"
              "       is not publishable. Buy a second seed before claiming anything about H1.")
    # price it with the confirmed rates
    try:
        from slack_value import cells
        st = cells("results/smolvla_feasibility.csv")
        E_OK, E_FAIL, S_OK, S_FAIL = 125.0, 400.0, 80.0, 285.0

        def eps(s, ta=10):
            per, L = ta * DT, s["lat"]
            return ((s["busy"] * L / 1000 + s["idle"] * (per - L) / 1000) / ta if L <= per
                    else (s["busy"] * L / 1000) / (L / DT))

        def es(s, pr):
            return (pr * (E_OK + eps(s) * S_OK) + (1 - pr) * (E_FAIL + eps(s) * S_FAIL)) / pr

        conf = {2: r2 / 100, 4: r4 / 100}
        dec = min(st, key=eps)
        jnt = min((s for s in st if max(1, math.ceil(s["lat"] / DT)) in conf),
                  key=lambda s: es(s, conf[max(1, math.ceil(s["lat"] / DT))]))
        ed = es(dec, conf.get(max(1, math.ceil(dec["lat"] / DT)), r4 / 100))
        ej = es(jnt, conf[max(1, math.ceil(jnt["lat"] / DT))])
        print(f"\n    decoupling gap on THESE measured rates: decoupled {dec['tag']} {ed:.0f} J vs "
              f"joint {jnt['tag']} {ej:.0f} J = {100 * (ed - ej) / ej:+.1f}%")
    except Exception as e:                                   # noqa: BLE001
        print(f"    (pricing skipped: {e})")


if __name__ == "__main__":
    for f in (gate_b4, gate_h5, gate_h1):
        f()
    print()
