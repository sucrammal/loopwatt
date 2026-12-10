"""Re-run the hardware join with the staleness roof instead of the chunk deadline.

Context: docs/checkpoint_2026-11-30.md. In sim, stalling (d > T_a) is nearly free in success terms,
while acting on an observation more than ~10 control steps old is fatal. So the feasibility test the
hardware join has used since P2 (inference must finish inside the chunk, L <= T_a * dt) was the wrong
constraint. This script swaps it for the staleness roof (d = ceil(L / dt) <= d_max) and asks what
that does to the cheapest power state, per board.

What changes besides the predicate
----------------------------------
1. Stalls now cost energy, not feasibility. When L > T_a * dt the arm holds for (d - T_a) steps per
   chunk, so the same task takes longer. Comparing average watts would hide that, so every cell is
   scored by P_eff = (energy per chunk) / (T_a * dt): watts per unit of task progress. For a
   stall-free cell P_eff is just the average power.
2. dt. The grid's duty runs were measured at the rig's 30 Hz; LIBERO runs at 20 Hz. Duty power
   depends on dt (the idle gap between inferences), so 20 Hz power is MODELLED from the grid's own
   busy and idle runs:
       E_chunk = P_busy * L + P_idle * max(0, T_a * dt - L),   period = max(T_a * dt, L)
   The model is checked against the measured 30 Hz duty runs before it is used (see "model check").
3. The roof in steps or in seconds. The roof (d <= 10) was found at 20 Hz, i.e. 500 ms. We do not
   know yet whether the policy's limit is in steps or in seconds, so both are reported: 333 ms
   (10 steps at 30 Hz) and 500 ms (10 steps at 20 Hz).

Caveats that travel with every number here
------------------------------------------
- This is the DIFFUSION POLICY's latency (TensorRT FP16, horizon 64). SmolVLA, the policy in sim,
  has its own latency and is not in this grid.
- The Nano has one run per cell; the AGX median replicate sd is ~0.03 W. Nano margins below that
  are suggestive, not established.
- Boards are never pooled (different power rails); select_board_df does the filtering.
- 15W/30W modes need a reboot on the AGX, so they are static baselines only ("all" vs "live").

  python analysis/staleness_join.py
"""
import argparse
import math

import numpy as np
import pandas as pd

from grid_defects import clean_df, select_board_df

K_MIN = 4  # Diffusion Policy is unusable below K=4 (results/stale_sweep_v2_lowk.csv)


def load(path, board, engine, resize, horizon):
    g = clean_df(pd.read_csv(path))
    g = select_board_df(g, board)
    g = g[(g.engine == engine) & (g.resize == resize) & (g.horizon == horizon)]
    g = g[~g.tag.str.contains("smoke|g1a|REALCFG", regex=True)]
    busy = (g[g.run == "busy"].groupby(["tag", "k"])
            .agg(L_med=("lat_med_ms", "median"), L_p99=("lat_p99_ms", "median"),
                 P_busy=("p_mw", "median")).reset_index())
    idle = g[g.run == "idle"].groupby("tag").agg(P_idle=("p_mw", "median")).reset_index()
    duty = (g[g.run == "duty"].groupby(["tag", "k", "ta"])
            .agg(P_duty30=("p_mw", "mean"), sd30=("p_mw", "std"), n=("p_mw", "size"),
                 stalls30=("stalls", "max")).reset_index())
    t = duty.merge(busy, on=["tag", "k"]).merge(idle, on="tag", how="left")
    for c in ["P_busy", "P_idle", "P_duty30", "sd30"]:
        t[c] = t[c] / 1000.0
    t["k"] = t.k.astype(int)
    t["ta"] = t.ta.astype(int)
    t["live"] = t.tag.str.match(r"^(MAXN|MODE_50W)") if board == "agx_orin" else True
    return t[t.k >= K_MIN].copy()


def model(t, dt_ms):
    """Average power and effective power (W per unit task progress) at control period dt_ms."""
    chunk = t.ta * dt_ms
    period = np.maximum(chunk, t.L_med)
    e = t.P_busy * t.L_med + t.P_idle * np.maximum(0.0, chunk - t.L_med)
    return e / period, e / chunk


def pick(df, col):
    if df.empty:
        return None
    return df.loc[df[col].idxmin()]


def fmt(r, col):
    if r is None:
        return "none feasible"
    return f"{r.tag:<20} K={r.k:<2} T_a={r.ta:<2} L={r.L_med:6.1f} ms  {col}={r[col]:.3f} W"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="results/chunk_bench.csv")
    ap.add_argument("--engine", default="tensorrt_fp16")
    ap.add_argument("--resize", default="none_crop432x576")
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--d-max", type=int, default=10, help="staleness roof in control steps")
    ap.add_argument("--out", default="results/staleness_join.csv")
    a = ap.parse_args()

    out = []
    for board in ["agx_orin", "orin_nano"]:
        t = load(a.grid, board, a.engine, a.resize, a.horizon)
        t["P_avg30_model"], t["P_eff30"] = model(t, 1000 / 30)
        t["P_avg20"], t["P_eff20"] = model(t, 1000 / 20)
        # Measured-power version of P_eff at 30 Hz, for cells that stall at 30 Hz.
        stretch30 = np.maximum(1.0, t.L_med / (t.ta * 1000 / 30))
        t["P_eff30_meas"] = t.P_duty30 * stretch30

        print(f"\n{'=' * 100}\n{board}  ({len(t)} cells, K>={K_MIN}, {a.resize})")

        # Model check against the measured 30 Hz duty runs.
        err = 100 * (t.P_avg30_model / t.P_duty30 - 1)
        print(f"model check, 30 Hz: modelled vs measured duty power  median {err.median():+.1f}%  "
              f"IQR [{err.quantile(.25):+.1f}, {err.quantile(.75):+.1f}]%  "
              f"max |err| {err.abs().max():.1f}%")

        scen = {
            # name: (feasible mask, objective column)
            "deadline @30Hz (old: measured, no stalls)": (t.stalls30 == 0, "P_duty30"),
            "roof 333ms @30Hz (d<=10 steps)": (t.L_med <= a.d_max * 1000 / 30, "P_eff30_meas"),
            "roof 500ms @30Hz (d<=15 steps)": (t.L_med <= 500, "P_eff30_meas"),
            "deadline @20Hz (model)": (t.L_med <= t.ta * 50, "P_eff20"),
            "roof 500ms @20Hz (d<=10 steps, model)": (t.L_med <= a.d_max * 50, "P_eff20"),
            "roof 333ms @20Hz (model)": (t.L_med <= 1000 * a.d_max / 30, "P_eff20"),
        }
        base = None
        for name, (mask, col) in scen.items():
            spaces = [("all", mask), ("live", mask & t.live)] if board == "agx_orin" else [("all", mask)]
            for sp, m in spaces:
                f = t[m]
                r = pick(f, col)
                # How many distinct power states win across the (K, T_a) cells? One winner
                # everywhere means the joint table collapses to a static choice (bad for H1).
                wins = f.loc[f.groupby(["k", "ta"])[col].idxmin()] if len(f) else f
                n_states = wins.tag.nunique()
                # Margin between the winner and the cheapest OTHER power state.
                other = f[f.tag != r.tag] if r is not None else f
                ro = pick(other, col)
                margin = (ro[col] - r[col]) if (r is not None and ro is not None) else math.nan
                print(f"\n  [{name}] [{sp}]")
                print(f"    cheapest: {fmt(r, col)}")
                print(f"    runner-up state: {fmt(ro, col)}   margin {margin:.3f} W")
                print(f"    distinct winning states across (K,T_a): {n_states}  "
                      f"{sorted(wins.tag.unique()) if len(wins) else ''}")
                out.append(dict(board=board, scenario=name, space=sp,
                                tag=None if r is None else r.tag,
                                k=None if r is None else r.k, ta=None if r is None else r.ta,
                                L_med=None if r is None else r.L_med, metric=col,
                                watts=None if r is None else round(r[col], 4),
                                runner_up=None if ro is None else ro.tag,
                                margin_w=round(margin, 4), n_winning_states=n_states,
                                n_feasible=int(m.sum())))
    pd.DataFrame(out).to_csv(a.out, index=False)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
