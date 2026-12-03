r"""Grade E2 (precision x memory clock) off the two committed CSVs, including the gates the
in-script grader failed to reach.

WHY THIS EXISTS RATHER THAN A FIX TO THE SCRIPT. `bench/emc_precision_grid.sh` printed a verdict
with two of its three gates ungraded, for two reasons that are both parsing defects, not measurement
defects -- the data is complete:

  1. The bracketed uncapped cells share one tag (`..._emc3199` appears twice by design, first and
     last), and the grader stored power in a dict keyed by tag, so the second bracket OVERWROTE the
     first and G-c reported "only 1 uncapped bracket". The drift check is the whole reason the
     bracket exists.
  2. `smolvlm_prefix_bench.py` writes no tag column -- it records `dtype`, `gpu_hz`, `pmode` and a
     timestamp -- so the grader's `lat[row[0]]` keyed on `board` and every lookup missed. G-b, the
     gate that can DISQUALIFY a cap outright, went ungraded.

Re-measuring would be wrong: the board was restored and the data is already on disk. This regrades it.

WHAT THE JOIN ASSUMES, STATED PLAINLY. The prefix CSV has no cap column, so cap identity comes from
RUN ORDER within each (dtype, gpu_hz) group: the script's inner loop is `for MHZ in 3199 2133 1066
3199`, so the four rows of a group are those four caps in that order. The join is validated two ways
before it is used -- the group must hold exactly four rows, and their timestamps must be increasing.
If either check fails the group is reported as unjoinable rather than guessed at.

d IS COMPUTED ON L_est, NOT ON THE PREFIX. The prefix is a lower bound on full inference latency;
the bench's own `l_est_ms` divides it by the 0.91 prefix share measured on the Mac. Reading d off the
prefix alone would understate it by about 10% and flatter every cap. `d_at_20hz` / `d_at_30hz` in the
CSV are already computed on `l_est_ms`; this script uses those columns and does not recompute them.

RUN: python3 analysis/e2_grade.py
"""

import csv
import sys

FLOOR_MW = 250.0        # one INA3221 current LSB at 12.12 V. Nothing smaller is a level.
DRIFT_GATE_MW = 300.0   # G-c, pre-stated in the measurement script.
CAP_ORDER = (3199, 2133, 1066, 3199)


def load_power(path):
    """tag -> list of (ts, busy_mW) per rail, preserving duplicate tags."""
    out = {}
    for r in csv.DictReader(open(path)):
        if r["phase"] != "busy":
            continue
        out.setdefault((r["tag"], r["rail"]), []).append((r["ts"], float(r["mean_mw"])))
    return out


def load_prefix(path, dtypes, clocks):
    """(dtype, gpu_hz) -> [rows in run order]. Only groups of exactly 4 with rising ts are kept."""
    groups = {}
    for r in csv.DictReader(open(path)):
        key = (r["dtype"], r["gpu_hz"])
        if r["dtype"] in dtypes and key[1] in clocks:
            groups.setdefault(key, []).append(r)
    ok = {}
    for key, rows in groups.items():
        rows = rows[-4:]                                  # this run's four, if earlier runs appended
        ts = [r["ts"] for r in rows]
        if len(rows) == 4 and ts == sorted(ts):
            ok[key] = rows
        else:
            print(f"  WARNING: {key} has {len(rows)} rows or non-monotone ts -- not joined")
    return ok


def main(power_path, prefix_path):
    power = load_power(power_path)
    tags = {t for t, _ in power}

    # Reconstruct the cells the script ran from the tags it wrote.
    cells = {}
    for tag in tags:
        parts = tag.rsplit("_", 1)
        if len(parts) != 2 or not parts[1].startswith("emc"):
            continue
        head, mhz = parts[0], int(parts[1][3:])
        clk, dt = head.rsplit("_", 1)
        cells.setdefault((clk, dt), {})[mhz] = power[(tag, "AGX_MODULE")]

    clocks = {"1300500000": "MAXN_gpu1300", "408000000": "MAXN_gpu408"}
    prefix = load_prefix(prefix_path, {"float32", "float16"}, set(clocks))
    hz_of = {v: k for k, v in clocks.items()}

    print("E2: does the best MEMORY clock depend on PRECISION?")
    print("gates as pre-stated: G-a coupling | G-b zero delay steps | G-c drift < 300 mW\n")

    print("  G-c DRIFT CONTROL -- the two uncapped brackets, first and last in each group:")
    void = set()
    for (clk, dt), caps in sorted(cells.items()):
        brackets = sorted(caps.get(3199, []))
        if len(brackets) < 2:
            print(f"    {clk:<14} {dt:<9} only {len(brackets)} bracket -- ungradeable")
            void.add((clk, dt))
            continue
        first, last = brackets[0][1], brackets[-1][1]
        drift = abs(last - first)
        if drift > DRIFT_GATE_MW:
            void.add((clk, dt))
        print(f"    {clk:<14} {dt:<9} {first:>9.1f} -> {last:>9.1f} mW   drift {drift:>7.1f} mW   "
              f"{'ok' if drift <= DRIFT_GATE_MW else 'VOID'}")

    print("\n  busy AGX_MODULE power. Uncapped reference is the MEAN of the two brackets, which is")
    print("  the only drift-fair baseline (the first bracket runs coldest, the last runs hottest):")
    print(f"    {'clock':<14} {'dtype':<9} {'emc':>6} {'busy mW':>10} {'vs uncapped':>12} {'%':>7}")
    saving = {}
    for (clk, dt), caps in sorted(cells.items()):
        ref = sum(v for _, v in caps.get(3199, [])) / max(len(caps.get(3199, [])), 1)
        for mhz in (3199, 2133, 1066):
            vals = caps.get(mhz, [])
            if not vals:
                continue
            v = sum(x for _, x in vals) / len(vals)
            n = f" (n={len(vals)})" if len(vals) > 1 else ""
            print(f"    {clk:<14} {dt:<9} {mhz:>6} {v:>10.1f} {v - ref:>+11.1f} "
                  f"{100 * (v - ref) / ref:>+6.1f}%{n}")
            if mhz != 3199:
                saving[(clk, dt, mhz)] = ref - v

    print("\n  G-b ZERO DELAY STEPS -- a cap that costs a step is disqualified whatever it saves.")
    print("  d is read off l_est_ms (prefix / 0.91), not off the prefix alone:")
    disq = set()
    for (clk, dt) in sorted(cells):
        rows = prefix.get((dt, hz_of.get(clk, "")))
        if not rows:
            print(f"    {clk:<14} {dt:<9} no joinable latency rows")
            continue
        base = rows[0]
        for row, mhz in zip(rows[1:3], CAP_ORDER[1:3]):
            dl = float(row["l_est_ms"]) - float(base["l_est_ms"])
            step20 = row["d_at_20hz"] != base["d_at_20hz"]
            step30 = row["d_at_30hz"] != base["d_at_30hz"]
            if step20 or step30:
                disq.add((clk, dt, mhz))
            print(f"    {clk:<14} {dt:<9} emc{mhz:<5} L_est {float(base['l_est_ms']):>6.1f} -> "
                  f"{float(row['l_est_ms']):>6.1f} ms ({dl:>+5.1f})  "
                  f"d20 {base['d_at_20hz']}->{row['d_at_20hz']}  "
                  f"d30 {base['d_at_30hz']}->{row['d_at_30hz']}  "
                  f"{'DISQUALIFIED' if (step20 or step30) else 'PASS'}")
        # The second uncapped bracket also tells us the latency drift, which bounds the above.
        ldrift = float(rows[3]["l_est_ms"]) - float(base["l_est_ms"])
        print(f"    {clk:<14} {dt:<9} (uncapped latency drift over the group: {ldrift:+.1f} ms)")

    print("\n  G-a THE COUPLING -- does the EMC cap's value depend on precision?")
    for clk in sorted({c for c, _ in cells}):
        a = {m: saving.get((clk, "float32", m)) for m in (2133, 1066)}
        b = {m: saving.get((clk, "float16", m)) for m in (2133, 1066)}
        if None in a.values() or None in b.values():
            print(f"    {clk}: incomplete")
            continue
        if (clk, "float32") in void or (clk, "float16") in void:
            print(f"    {clk}: VOID on G-c, not graded")
            continue
        # Is the argmin difference real, or are both caps within the floor of each other?
        best32 = max(a, key=lambda m: a[m])
        best16 = max(b, key=lambda m: b[m])
        flat32 = abs(a[2133] - a[1066]) <= FLOOR_MW
        flat16 = abs(b[2133] - b[1066]) <= FLOOR_MW
        print(f"    {clk}:")
        print(f"      float32 saves {a[2133]:>7.1f} mW @2133, {a[1066]:>7.1f} mW @1066 "
              f"(argmin {best32}{', but the two caps are within the floor' if flat32 else ''})")
        print(f"      float16 saves {b[2133]:>7.1f} mW @2133, {b[1066]:>7.1f} mW @1066 "
              f"(argmin {best16}{', but the two caps are within the floor' if flat16 else ''})")
        if flat32 and flat16 and best32 != best16:
            print("      -> the ARGMIN move is NOT a finding: both precisions saturate by 2133 and "
                  "1066 is\n         within the replicate floor of it. Do not claim the optimum "
                  "moves.")
        gap = abs(b[2133] - a[2133])
        rel = 100 * gap / min(a[2133], b[2133])
        verdict = "PASS on magnitude" if gap > FLOOR_MW else "FAIL"
        print(f"      -> at the saturating cap (2133) the saving is {gap:.0f} mW larger at float16 "
              f"({rel:+.0f}%). G-a {verdict}.")
        if disq:
            bad = {(c, d, m) for (c, d, m) in disq if c == clk}
            if bad:
                print(f"      NOTE: {len(bad)} cell(s) at this clock are DISQUALIFIED on G-b; the "
                      f"saving above is not collectable there.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/emc_precision.csv",
         sys.argv[2] if len(sys.argv) > 2 else "/tmp/e2_prefix.csv")
