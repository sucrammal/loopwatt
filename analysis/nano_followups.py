"""Grade the three Nano follow-ups: steady rails, thermal drift, EMC clock.

Each has a specific way of producing a believable wrong answer, and this script is built around
refusing those rather than around printing the numbers.

THERMAL DRIFT. The question is not "did latency change" but "did d change", because the success
rate is a function of d alone. A 15.2 ms drift at the TRT operating point crosses 200 ms and
moves d=4 to d=5, which costs 12 points. So this reports the margin to the next boundary, not
just the drift. It also refuses to call a drift real unless it exceeds the within-pass spread.

EMC. The knob writes to a debugfs node that can silently refuse, and the governor may override
it. A null here is indistinguishable from the sweep never having applied -- the exact trap
CLAUDE.md names ("cells suspiciously similar to their controls"). So this checks the tags are
actually distinct before it will interpret a flat result, and says plainly when it cannot tell.

RUN: sim/.venv/bin/python analysis/nano_followups.py
"""
import csv, pathlib, statistics as st, collections, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from e_succ_frontier import SUCCESS, success_rate

ROOT = pathlib.Path(__file__).resolve().parent.parent
HZ, DT = 20.0, 50.0


def drift():
    f = ROOT / "results/nano_thermal_drift.csv"
    print("=" * 78)
    print("B. THERMAL DRIFT at the TensorRT operating point")
    if not f.exists():
        print("  not run yet\n"); return
    rows = [r for r in csv.DictReader(open(f)) if r["run"] == "chunk_k1"]
    if len(rows) < 3:
        print(f"  only {len(rows)} passes; need at least 3 to speak of a trend\n"); return
    rows.sort(key=lambda r: float(r["rep"]))
    L = [float(r["lat_med_ms"]) for r in rows]
    t = [float(r["rep"]) for r in rows]
    # within-pass spread is the floor any drift must clear
    spread = st.median([float(r["lat_p90_ms"]) - float(r["lat_med_ms"]) for r in rows])
    first3, last3 = st.median(L[:3]), st.median(L[-3:])
    dr = last3 - first3
    print(f"  {len(rows)} passes over {t[-1]:.1f} min, L from {first3:.1f} to {last3:.1f} ms")
    print(f"  drift {dr:+.2f} ms ({100*dr/first3:+.1f}%)   within-pass p90-med spread {spread:.2f} ms")
    temps = [k for k in rows[0] if k.startswith("t_")]
    if temps:
        hot = max(temps, key=lambda k: float(rows[-1].get(k) or 0))
        print(f"  hottest zone {hot[2:]}: {rows[0].get(hot)} -> {rows[-1].get(hot)} C")
    d0, d1 = int(-(-first3 // DT)), int(-(-last3 // DT))
    margin = d1 * DT - last3
    print(f"  d {d0} -> {d1}   margin to d={d1+1} is {margin:.1f} ms "
          f"({100*margin/last3:.1f}% of current latency)")
    if abs(dr) <= spread:
        print(f"  VERDICT: no drift beyond the measurement floor. The <=15 s windows this project")
        print(f"           measures everything with are not hiding a thermal effect here.")
    elif d0 != d1:
        p0, p1 = success_rate(d0), success_rate(d1)
        print(f"  VERDICT: *** d MOVED. success {100*p0:.0f}% -> {100*p1:.0f}%. Every fixed-d")
        print(f"           number in this project is a cold-start number and must be requoted. ***")
    else:
        print(f"  VERDICT: real drift of {dr:+.2f} ms but d held at {d1}. Harmless at this")
        print(f"           operating point; {margin:.1f} ms of margin left before it is not.")
    print()


def emc():
    f = ROOT / "results/smolvla_emc_nano.csv"
    print("=" * 78)
    print("C. EMC MEMORY CLOCK -- did the knob apply, and did it pay?")
    if not f.exists():
        print("  not run yet\n"); return
    rows = [r for r in csv.DictReader(open(f)) if r["run"] == "chunk_k1"]
    if not rows:
        print("  no chunk_k1 rows\n"); return
    # Latency alone cannot answer this. The pre-stated gate in bench/emc_precision_grid.sh is
    # G-b: a cap that costs a delay step is disqualified whatever it saves, because one step from
    # d=4 raises the arm-only E_succ floor above the reference. So report d and energy, not ms.
    g = collections.defaultdict(list)
    for r in rows:
        g[r["tag"]].append((float(r["lat_med_ms"]), float(r["busy_VDD_IN_mW"]) / 1000.0))
    def emc_of(tag):
        return int(tag.rsplit("emc", 1)[1]) if "emc" in tag else 0
    print(f"  {'EMC MHz':>8s} {'L ms':>8s} {'d':>3s} {'P_busy W':>9s} {'E/call J':>9s} {'vs 3199':>10s}")
    stat = {}
    for tag in sorted(g, key=lambda k: -emc_of(k)):
        L = st.median([v[0] for v in g[tag]]); P = st.median([v[1] for v in g[tag]])
        stat[emc_of(tag)] = (L, P, P * L / 1000.0, -(-L // 50))
    base = stat.get(3199)
    for mhz, (L, P, E, d) in stat.items():
        rel = f"{100*(E-base[2])/base[2]:+.1f}%" if base else "--"
        print(f"  {mhz:8d} {L:8.1f} {int(d):3d} {P:9.2f} {E:9.3f} {rel:>10s}")
    Ls = [v[0] for v in stat.values()]
    rng = max(Ls) - min(Ls)
    distinct = len(stat)
    print()
    if distinct < 2:
        print("  CANNOT INTERPRET: only one distinct tag. The EMC write did not change the state")
        print("  label, so a flat result here is indistinguishable from the knob never applying.")
    elif rng < 5.0:
        print(f"  Range across {distinct} states is {rng:.1f} ms, under the 5 ms floor.")
        print("  CANNOT INTERPRET AS A NULL: verify the tags carry different live EMC rates. If")
        print("  they do not, the governor overrode the write and nothing was swept. CLAUDE.md:")
        print("  'cells suspiciously similar to their controls' -- check the mechanism, not the output.")
    else:
        print(f"  Range {rng:.1f} ms across {distinct} EMC rates -- the knob applied and it moves latency.")
        if base:
            d0 = int(base[3])
            kept = [(m, v) for m, v in stat.items() if int(v[3]) == d0 and m != 3199]
            cost = [(m, v) for m, v in stat.items() if int(v[3]) > d0]
            print(f"  G-b (no delay step): reference d={d0} at 3199 MHz.")
            if kept:
                best = min(kept, key=lambda kv: kv[1][2])
                print(f"    PASSES at {', '.join(str(m) for m, _ in kept)} MHz; cheapest is "
                      f"{best[0]} MHz at {100*(best[1][2]-base[2])/base[2]:+.1f}% energy per call.")
            else:
                print("    NO capped rate holds d. Every cap that saves energy costs a step.")
            for m, v in cost:
                print(f"    DISQUALIFIED {m} MHz: d {d0} -> {int(v[3])}, "
                      f"{100*(v[2]-base[2])/base[2]:+.1f}% energy but a step of staleness.")
        print("  With the encoder at 95% of latency, this is the bandwidth limit showing up.")
    print()


def rails_coverage():
    f = ROOT / "results/rail_split_nano_steady.csv"
    print("=" * 78)
    print("A. STEADY-STATE RAIL COVERAGE")
    if not f.exists():
        print("  not run yet\n"); return
    tags = sorted({r["tag"] for r in csv.DictReader(open(f)) if r.get("rail") == "VDD_IN"})
    want = [f"MAXN_SUPER_gpu{g}" for g in (1020, 918, 816, 714, 612, 510, 408, 306)]
    have = [t for t in want if t in tags]
    print(f"  {len(have)}/8 states have steady-state rails")
    missing = [t for t in want if t not in tags]
    print("  missing: " + (", ".join(missing) if missing else "none -- all 8 now quotable"))
    print()


if __name__ == "__main__":
    rails_coverage(); drift(); emc()
