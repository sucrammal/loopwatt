"""Turn bench/chunk_bench.py's CSV into the three P1 answers (docs/P1_guide.md, "What we read off these tables").

  Table A   one inference per (power state, K, engine): L_med, L_p99, P_busy, P_idle, E_inf
  Table B   one complete chunk per (state, K, T_a): slack, feasible, P_chunk measured vs formula, E_chunk
  H1 map    the cheapest feasible power state for each (K, T_a). If that state CHANGES across the grid,
            the two knobs are coupled, which is the hardware half of H1. If one state wins everywhere,
            the power state can be tuned on its own and H1 is not supported on this board.

Usage: python analysis/grid_report.py results/chunk_bench.csv [--sigma 80] [--engine tensorrt_fp16]
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from grid_defects import DEFAULT_BOARD, clean_rows, select_board

DT_MS = 1000.0 / 30.0


def f(x):
    return float(x) if x not in (None, "") else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv", nargs="?", default="results/chunk_bench.csv")
    p.add_argument("--sigma", type=float, default=80.0, help="safety margin in ms (G1a uses 80)")
    p.add_argument("--engine", help="only this engine, e.g. tensorrt_fp16 or pytorch")
    p.add_argument("--horizon", type=int, help="only this horizon")
    p.add_argument("--resize", help="only this preprocessing, as chunk_bench writes it, e.g. "
                   "none_crop432x576 (the deployed config) or 240x320 (the Oct 14 runs). Mixing two "
                   "preprocessing configs in one H1 map would compare states measured on "
                   "different networks.")
    p.add_argument("--skip-tags", default="smoke,g1a",
                   help="drop tags containing any of these: one-off runs are not power states, and "
                        "counting them as separate states would fake H1's coupling")
    p.add_argument("--board", default=DEFAULT_BOARD,
                   help="which board to report, e.g. agx_orin or orin_nano. The H1 map is only "
                        "meaningful within one board: p_mw comes off a different rail on each, so "
                        "pooling them would compare module power against whole-board power and "
                        "invent a coupling that is really a rail change.")
    args = p.parse_args()

    rows = clean_rows(list(csv.DictReader(Path(args.csv).open())))
    rows = select_board(rows, args.board)
    print(f"board: {args.board}  ({len(rows)} rows)")
    skip = [s for s in args.skip_tags.split(",") if s]
    rows = [r for r in rows if not any(s in r["tag"] for s in skip)]
    if args.engine:
        rows = [r for r in rows if r["engine"] == args.engine]
    if args.horizon:
        rows = [r for r in rows if r["horizon"] == str(args.horizon)]
    if args.resize:
        rows = [r for r in rows if r["resize"] == args.resize]
    elif len({r["resize"] for r in rows}) > 1:
        print(f"NOTE: {sorted({r['resize'] for r in rows})} are all present. Pass --resize to pick "
              f"one; the H1 map is only meaningful within a single preprocessing config.")

    # Keep only the newest run_id per (tag, engine, horizon, resize), so re-runs replace old points.
    newest = {}
    for r in rows:
        key = (r["tag"], r["engine"], r["horizon"], r["resize"])
        newest[key] = max(newest.get(key, ""), r["run_id"])
    rows = [r for r in rows if newest[(r["tag"], r["engine"], r["horizon"], r["resize"])] == r["run_id"]]

    idle = {(r["tag"], r["engine"]): f(r["p_mw"]) for r in rows if r["run"] == "idle"}
    busy = {(r["tag"], r["engine"], int(r["k"])): r for r in rows if r["run"] == "busy"}
    duty = [r for r in rows if r["run"] == "duty"]

    print(f"\n=== Table A: one inference (sigma = {args.sigma:.0f} ms) ===")
    print(f"{'power state':<20} {'engine':<16} {'K':>3} {'L_med':>8} {'L_p99':>8} {'P_busy':>8} "
          f"{'P_idle':>8} {'E_inf':>8} {'temp':>6}")
    for (tag, eng, k), r in sorted(busy.items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][2])):
        pb, pi, lm = f(r["p_mw"]), idle.get((tag, eng)), f(r["lat_med_ms"])
        e_inf = pb / 1000 * lm / 1000 if pb and lm else None
        print(f"{tag:<20} {eng:<16} {k:>3} {lm:>7.1f}  {f(r['lat_p99_ms']):>7.1f}  "
              f"{(pb or 0) / 1000:>7.1f}  {(pi or 0) / 1000:>7.1f}  "
              f"{e_inf if e_inf is None else f'{e_inf:7.3f}'}  {f(r['temp_c']) or 0:>5.1f}")

    print("\n=== Table B: one complete chunk ===")
    print(f"{'power state':<20} {'engine':<16} {'K':>3} {'T_a':>4} {'chunk':>7} {'slack':>8} {'feas':>5} "
          f"{'P_meas':>8} {'P_form':>8} {'E_chunk':>8} {'stalls':>8}")
    best = defaultdict(list)   # (engine, k, ta) -> [(E_chunk, tag, P_chunk)]
    for r in sorted(duty, key=lambda r: (r["engine"], r["tag"], int(r["k"]), int(r["ta"]))):
        tag, eng, k, ta = r["tag"], r["engine"], int(r["k"]), int(r["ta"])
        chunk = ta * DT_MS
        p99, pm = f(r["lat_p99_ms"]), f(r["p_mw"])
        pb, pi = f(busy[(tag, eng, k)]["p_mw"]), idle.get((tag, eng))
        lm = f(busy[(tag, eng, k)]["lat_med_ms"])
        slack = chunk - p99
        stalls, n = int(r["stalls"] or 0), int(r["n"] or 0)
        feas = slack >= args.sigma and stalls == 0
        # P_chunk formula from docs/P1_guide.md section 2: (E_inf + P_idle * idle time) / chunk.
        form = (pb * lm + pi * max(0.0, chunk - lm)) / chunk if pb and pi else None
        e_chunk = pm / 1000 * chunk / 1000 if pm else None
        if feas and e_chunk:
            best[(eng, k, ta)].append((e_chunk, tag, pm / 1000))
        print(f"{tag:<20} {eng:<16} {k:>3} {ta:>4} {chunk:>6.0f}  {slack:>7.0f}  "
              f"{'yes' if feas else 'NO':>5} {(pm or 0) / 1000:>7.1f}  "
              f"{'' if form is None else f'{form / 1000:7.1f}'}  "
              f"{'' if e_chunk is None else f'{e_chunk:7.2f}'}  {stalls:>4}/{n:<4}")

    print("\n=== H1 map: cheapest feasible power state per (K, T_a) ===")
    print("(E_chunk in J; 'none feasible' means every state stalls or has slack < sigma)")
    engines = sorted({e for e, _, _ in best} | {r["engine"] for r in duty})
    for eng in engines:
        ks = sorted({k for r in duty if r["engine"] == eng for k in [int(r["k"])]})
        tas = sorted({t for r in duty if r["engine"] == eng for t in [int(r["ta"])]})
        if not ks:
            continue
        print(f"\n{eng}:")
        print("  " + f"{'K':>4}" + "".join(f"  {'T_a=' + str(t):<32}" for t in tas))
        winners = set()
        for k in ks:
            cells = []
            for t in tas:
                cand = sorted(best.get((eng, k, t), []))
                if not cand:
                    cells.append(f"  {'none feasible':<32}")
                    continue
                e, tag, pw = cand[0]
                winners.add(tag)
                cells.append(f"  {tag + f' ({e:.2f} J, {pw:.1f} W)':<32}")
            print("  " + f"{k:>4}" + "".join(cells))
        if len(winners) > 1:
            print(f"  -> {len(winners)} different states win across the grid: the knobs are coupled (H1).")
        elif winners:
            print(f"  -> {winners.pop()} wins everywhere: no coupling on this board for {eng}.")


if __name__ == "__main__":
    main()
