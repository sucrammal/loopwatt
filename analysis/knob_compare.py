"""Compare algorithmic-knob cells on success, energy per success, and paired McNemar.

G7 (`libero_gate.py`) asks one question about one knob: does success move with K? It answered no.
This asks the question that replaced it: of the knobs that survived the latency screen
(`sim/knob_screen.py`), which one changes success at the delay the hardware actually imposes?

A cell is (K, T_a, resolution, cameras, RTC, d). Every cell in these files is seeded from the same
base, so cells share init states AND sampling noise and the comparison is paired on init state.
Pairing matters more than it looks at n=10: the unpaired test throws away the fact that the same
scene either is or is not solvable, which is most of the signal.

Pairs are reported only when two cells differ in EXACTLY ONE knob, because that is the only
comparison that attributes an effect to a knob. Two cells differing in both resolution and d tell
you nothing about either.

Older files (results/staleness.csv) predate the res/cameras/rtc columns; they are read as the
checkpoint's own configuration, which is what they were.

  python analysis/knob_compare.py sim/results/knob_rollouts.csv sim/results/staleness.csv
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from libero_gate import mcnemar_exact, wilson

DEFAULTS = {"res": "512", "cameras": "both", "vlm_layers": "16", "rtc": "off",
            "rtc_sched": "", "rtc_weight": ""}
KNOBS = ("k", "ta", "res", "cameras", "vlm_layers", "rtc", "rtc_sched", "rtc_weight", "d")


def cell_of(row):
    return tuple(row.get(f) or DEFAULTS.get(f, "") for f in KNOBS)


def label(cell):
    k, ta, res, cams, layers, rtc, sched, weight, d = cell
    # Rows written before the sched/weight columns existed ran RTCConfig's defaults.
    tag = f"rtc={rtc}" if rtc == "off" else f"rtc={(sched or 'LINEAR').lower()}/{weight or 10.0}"
    return (f"K={k:<2} Ta={ta:<2} res={res:<3} {cams:<9} L{layers:<2} {tag:<16} d={d:<2}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csvs", nargs="+")
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--task-id", default="0")
    a = p.parse_args()

    by_cell = defaultdict(list)
    for path in a.csvs:
        for r in csv.DictReader(Path(path).open()):
            if r["suite"] != a.suite or r["task_id"] != str(a.task_id):
                continue
            by_cell[cell_of(r)].append(r)

    if not by_cell:
        raise SystemExit("no rows matched")

    print(f"{'cell':<48} {'n':>3} {'succ':>6} {'rate':>7} {'95% Wilson':>18} "
          f"{'L_med':>7} {'steps':>6} {'E_act/succ':>11}")
    # Sorted by d first, because d is the constraint everything else is judged against.
    order = [KNOBS.index(f) for f in ("d", "res", "cameras", "vlm_layers", "rtc", "k")]
    for cell in sorted(by_cell, key=lambda c: tuple(c[i].rjust(4) for i in order)):
        rs = by_cell[cell]
        n = len(rs)
        s = sum(int(r["success"]) for r in rs)
        lo, hi = wilson(s, n)
        lats = sorted(float(r["lat_med_ms"]) for r in rs if r["lat_med_ms"])
        steps = sorted(int(r["steps"]) for r in rs)
        e_act = sum(float(r["e_actuator_j"]) for r in rs)
        # Energy per SUCCESS, over all attempts including failures: the project's metric, and the
        # reason a cheap configuration that drops the task is not cheap.
        per_succ = f"{e_act / s:11.1f}" if s else f"{'inf':>11}"
        print(f"{label(cell):<48} {n:>3} {s:>6} {s / n:>7.1%} "
              f"{f'[{lo:.0%}, {hi:.0%}]':>18} {lats[len(lats) // 2] if lats else 0:>7.1f} "
              f"{steps[len(steps) // 2]:>6} {per_succ}")

    print("\npaired comparisons (cells differing in exactly one knob, McNemar on shared init "
          "states)")
    cells = sorted(by_cell)
    any_pair = False
    for i, x in enumerate(cells):
        for y in cells[i + 1:]:
            diff = [KNOBS[j] for j in range(len(KNOBS)) if x[j] != y[j]]
            if len(diff) != 1:
                continue
            lx = {r["init_state"]: int(r["success"]) for r in by_cell[x]}
            ly = {r["init_state"]: int(r["success"]) for r in by_cell[y]}
            shared = sorted(set(lx) & set(ly))
            if not shared:
                continue
            any_pair = True
            b = sum(1 for k in shared if ly[k] and not lx[k])
            c = sum(1 for k in shared if lx[k] and not ly[k])
            print(f"  {diff[0]}: {x[KNOBS.index(diff[0])]} -> {y[KNOBS.index(diff[0])]}")
            print(f"      {label(x)}  {sum(int(r['success']) for r in by_cell[x])}/"
                  f"{len(by_cell[x])}")
            print(f"      {label(y)}  {sum(int(r['success']) for r in by_cell[y])}/"
                  f"{len(by_cell[y])}")
            print(f"      n_shared={len(shared)}  only_second={b}  only_first={c}  "
                  f"concordant={len(shared) - b - c}  exact McNemar p={mcnemar_exact(b, c):.4f}")
    if not any_pair:
        print("  none: no two cells differ in exactly one knob with shared init states.")


if __name__ == "__main__":
    main()
