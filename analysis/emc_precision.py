#!/usr/bin/env python3
"""G-a: does the best memory clock depend on the precision the model runs at?

Why a second grader. The one embedded in bench/emc_precision_grid.sh cannot answer this: it
keys latency rows by column 0, which is `board` and reads "agx_orin" for every row, so all 16
collapse to one key and no cell ever matches. It reported "no uncapped latency recorded" for
every cell while a complete 16-row latency log sat next to it. Power alone cannot grade G-a,
because the gate is about ENERGY, and the Nano has already shown a 25% power cut costing 14.4%
more energy once latency is included.

The prefix bench writes no tag, so cells are matched on (dtype, gpu_hz) plus append order
within each group -- the grid runs emc in the fixed order [3199, 2133, 665, 3199], and the two
3199 cells are the G-c drift bracket.
"""
import collections, csv, pathlib, re, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
EMC_ORDER = [3199, 2133, 666, 3199]        # 665 is requested; 666 is what the kernel returns
FLOOR_MW = 250.0                            # one INA3221 LSB at 12.12 V; nothing smaller is a level


def load():
    lat = collections.defaultdict(list)
    for r in csv.DictReader(open(ROOT / "results/e2_prefix.csv")):
        # d is ceil(l_est/50), not ceil(prefix/50): l_est adds the action expert, so it is the
        # delay the robot actually sees. Carry it, because a step decided by 1 ms of margin is
        # not the same finding as one decided by 30.
        lat[(r["dtype"], int(r["gpu_hz"]) // 10**6)].append(
            (float(r["prefix_med_ms"]), int(r["d_at_20hz"]), float(r["l_est_ms"])))
    pw = {}
    for r in csv.DictReader(open(ROOT / "results/emc_precision_agx.csv")):
        if r["phase"] == "busy" and r["rail"] == "AGX_MODULE":
            m = re.match(r"MAXN_gpu(\d+)_(float\d+)_emc(\d+)$", r["tag"])
            if m:
                pw[(m.group(2), int(m.group(1)), int(m.group(3)))] = float(r["mean_mw"])
    return lat, pw


def main():
    lat, pw = load()
    print("=" * 78)
    print("G-a: DOES THE BEST MEMORY CLOCK DEPEND ON PRECISION?")
    print("  prefix only (SmolVLM2-500M), 2 images. Energy = P_busy x L, the quantity the gate names.")
    print()
    best = {}
    for clk in (1300, 408):
        for dt in ("float32", "float16"):
            Ls = lat.get((dt, clk))
            if not Ls or len(Ls) != 4:
                print(f"  {dt} @ {clk}: expected 4 latency rows, got {len(Ls or [])}"); continue
            # G-c first: the run is only worth grading if the two uncapped brackets agree.
            Ls, Ds, Es = [x[0] for x in Ls], [x[1] for x in Ls], [x[2] for x in Ls]
            drift = abs(Ls[0] - Ls[3])
            print(f"  --- {dt} @ gpu{clk} MHz    (G-c drift bracket {Ls[0]:.1f} vs {Ls[3]:.1f} ms"
                  f" = {drift:.1f} ms)")
            print(f"      {'EMC':>6} {'L ms':>8} {'dL':>8} {'P_busy mW':>11} {'E mJ':>9} {'vs uncapped':>12}")
            base = None
            rows = []
            for i, mhz in enumerate(EMC_ORDER[:3]):
                L = Ls[i]
                P = pw.get((dt, clk, mhz))
                if P is None:
                    print(f"      {mhz:>6} {L:8.1f}  (no power row)"); continue
                E = P * L / 1000.0
                if base is None:
                    base = E
                step = Ds[i] - Ds[0]
                rows.append((mhz, L, P, E, step))
                # How far past the boundary did it land? A step won by 1.5 ms against a 50 ms
                # bucket is a knife-edge, and the prefix iqr alone is ~0.6 ms.
                over = Es[i] - 50.0 * Ds[0]
                flag = ("" if step <= 0 else
                        f"  G-b FAIL d {Ds[0]}->{Ds[i]} (over by {over:.1f} ms"
                        + ("  KNIFE-EDGE)" if over < 5.0 else ")"))
                print(f"      {mhz:>6} {L:8.1f} {100*(L-Ls[0])/Ls[0]:+7.1f}% {P:11.0f} {E:9.0f}"
                      f" {100*(E-base)/base:+11.1f}%{flag}")
            if rows:
                arg = min(rows, key=lambda r: r[3])
                # G-b is absolute: a cap that costs a delay step is disqualified whatever it saves,
                # because one step lifts the arm-only E_succ floor above the reference. So the
                # argmin that counts is the argmin among the cells that hold d.
                legal = [r for r in rows if r[4] <= 0]
                arg_gb = min(legal, key=lambda r: r[3]) if legal else None
                best[(dt, clk)] = (arg[0], arg[3], rows, arg_gb[0] if arg_gb else None)
                print(f"      argmin energy: {arg[0]} MHz"
                      + (f"   |   argmin that HOLDS d: {arg_gb[0]} MHz" if arg_gb
                         else "   |   no cap holds d"))
            print()

    print("=" * 78)
    print("THE GATE")
    for clk in (1300, 408):
        a, b = best.get(("float32", clk)), best.get(("float16", clk))
        if not (a and b):
            continue
        print(f"  gpu{clk} MHz:  float32 argmin {a[0]} MHz   float16 argmin {b[0]} MHz")
        print(f"               after G-b:  float32 {a[3]} MHz   float16 {b[3]} MHz")
        if a[0] != b[0] and a[3] == b[3]:
            print("    G-a passes on raw argmin, but G-b DISQUALIFIES the winner that separated")
            print(f"    them: both precisions fall back to {a[3]} MHz once a cap that costs a")
            print("    delay step is ruled out. The coupling is real in energy and does not")
            print("    survive the delay constraint -- which is the constraint that decides.")
        elif a[0] != b[0]:
            print("    G-a PASSES on argmin: the energy-optimal memory clock MOVES with precision.")
            print("    That is the knob ActTune holds fixed while sweeping the knob that acts on it.")
            print("    CHECK THE MARGINS ABOVE before quoting this: if the G-b failure that")
            print("    separated the two precisions is flagged KNIFE-EDGE, the separation rests")
            print("    on a few ms against a 50 ms bucket and is not a result.")
        else:
            # Same winner is not the same thing as no coupling -- report how far apart the
            # runners-up are, because that is what a lookup table would get wrong.
            print("    Same argmin, so G-a does NOT pass on argmin.")
            for dt, s in (("float32", a), ("float16", b)):
                sens = [(m, 100 * (e - s[2][0][3]) / s[2][0][3]) for m, _, _, e, _ in s[2]]
                print(f"      {dt}: " + ", ".join(f"{m} MHz {d:+.1f}%" for m, d in sens))
            la = [100 * (r[1] - a[2][0][1]) / a[2][0][1] for r in a[2]]
            lb = [100 * (r[1] - b[2][0][1]) / b[2][0][1] for r in b[2]]
            print(f"      latency cost of the 666 cap: float32 {la[2]:+.1f}%, float16 {lb[2]:+.1f}%"
                  f"  ({lb[2]/la[2]:.1f}x more sensitive at fp16)")
    print()


if __name__ == "__main__":
    main()
