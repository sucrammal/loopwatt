"""Join the hardware grid (stage 1) with the policy quality profile (stage 2) into the controller's table.

For every (power state S, K, T_a) measured by bench/chunk_bench.py:
    feasible    L_p99 + sigma <= T_a * dt                       (no stall)
    d           ceil(L_med / dt)                                (delay the async splice engine pays)
    power       P_chunk (W) -- task time is fixed by the control rate, so energy per phase = P x duration
    error[phi]  e_joint(phi, K, d, T_a) from analysis/stale_sweep.py, linear in d between measured delays

Then, for an error budget eps (same for every phase, since e_joint has one reference for all phases):
    per-phase table   cheapest feasible config with error <= eps, chosen separately per phase
    best static       cheapest single config that meets eps in EVERY phase
    saving            time-weighted per-phase power vs best static (phase durations from the replayed demos)

Two state spaces are reported: "all" (every measured state, incl. 15W/30W that need a reboot, so only valid
as static baselines) and "live" (MAXN/50W x GPU clock, the states a runtime controller can switch between;
EMC-cap points included but flagged, since EMC switch time is not measured yet).

  python analysis/join_table.py --grid results/chunk_bench.csv --quality results/stale_sweep_h64.csv
"""
import argparse
import math

import numpy as np
import pandas as pd

from grid_defects import DEFAULT_BOARD, clean_df, select_board_df

DT = 1000.0 / 30.0
PHASES = ["approach", "grasp", "transport", "insert", "release", "retreat"]


def load_grid(path, engine, resize, horizon, sigma, board=DEFAULT_BOARD):
    g = clean_df(pd.read_csv(path))
    # One board at a time. The `live` regex below matches `^MAXN`, and the Nano's power mode
    # is tagged MAXN_SUPER_gpu*, so without this the join would treat another board's rows --
    # measured on a different power rail -- as switchable states of this one.
    g = select_board_df(g, board)
    g = g[(g.engine == engine) & (g.resize == resize) & (g.horizon == horizon)]
    g = g[~g.tag.str.contains("smoke|g1a|REALCFG", regex=True)]
    busy = g[g.run == "busy"][["tag", "k", "lat_med_ms", "lat_p99_ms"]]
    duty = g[g.run == "duty"][["tag", "k", "ta", "p_mw"]]
    t = duty.merge(busy, on=["tag", "k"])
    t["k"] = t.k.astype(int)
    t["ta"] = t.ta.astype(int)
    t["feasible"] = t.lat_p99_ms + sigma <= t.ta * DT
    t["d"] = np.ceil(t.lat_med_ms / DT).astype(int)
    t["P_W"] = t.p_mw / 1000.0
    t["live"] = t.tag.str.match(r"^(MAXN|MODE_50W)")
    t["emc"] = t.tag.str.contains("emccap")
    return t


def err_lookup(q, metric="e_joint"):
    """(phase, k, ta) -> sorted (d array, e array) for linear interpolation in d.

    metric picks the reference the error is scored against:
      e_joint  the policy's own high-step on-time output  (self-consistency)
      e_gt     the action the human performed in that frame (behaviour-cloning error)
    """
    tab = {}
    for (ph, k, ta), s in q.groupby(["phase", "k", "ta"]):
        s = s.sort_values("d")
        tab[(ph, int(k), int(ta))] = (s.d.to_numpy(float), s[metric].to_numpy(float))
    return tab


def err(tab, ph, k, ta, d):
    key = (ph, k, ta)
    if key not in tab:
        return math.nan
    ds, es = tab[key]
    if d > ds.max():
        return math.nan  # beyond what was measured: treat as unknown, not as acceptable
    return float(np.interp(d, ds, es))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--grid", default="results/chunk_bench.csv")
    p.add_argument("--quality", default="results/stale_sweep_h64.csv")
    p.add_argument("--frames", default=None, help="stale_sweep frames CSV, for phase time weights")
    p.add_argument("--engine", default="tensorrt_fp16")
    p.add_argument("--resize", default="none_crop432x576")
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--sigma", type=float, default=80.0)
    p.add_argument("--eps", type=float, nargs="+", default=[0.02, 0.03, 0.05, 0.08])
    p.add_argument("--metric", default="e_joint", choices=["e_joint", "e_gt"],
                   help="error reference: e_joint = policy vs itself, e_gt = policy vs recorded action")
    p.add_argument("--out", default="results/join_table.csv")
    p.add_argument("--board", default=DEFAULT_BOARD,
                   help="which board's grid to join, e.g. agx_orin or orin_nano. Pooling two boards "
                        "would mix power rails that are not comparable, so one is picked here rather "
                        "than defaulting to everything in the file.")
    a = p.parse_args()

    grid = load_grid(a.grid, a.engine, a.resize, a.horizon, a.sigma, a.board)
    print(f"board: {a.board}")
    q = pd.read_csv(a.quality)
    tab = err_lookup(q, a.metric)
    frames = a.frames or a.quality.replace(".csv", "_frames.csv")
    fr = pd.read_csv(frames)
    fr = fr[(fr.k == fr.k.iloc[0]) & (fr.d == 0) & (fr.ta == fr.ta.iloc[0])]
    w = fr.phase.value_counts(normalize=True).reindex(PHASES).fillna(0)
    print(f"metric: {a.metric}")
    print("phase time weights (from replayed demos):", w.round(3).to_dict())

    rows = []
    for _, r in grid.iterrows():
        for ph in PHASES:
            rows.append(dict(tag=r.tag, k=r.k, ta=r.ta, L_med=r.lat_med_ms, L_p99=r.lat_p99_ms, d=r.d,
                             P_W=r.P_W, feasible=r.feasible, live=r.live, emc=r.emc, phase=ph,
                             err=err(tab, ph, r.k, r.ta, r.d)))
    J = pd.DataFrame(rows)
    J.round(4).to_csv(a.out, index=False)

    for space, mask in [("all states (15W/30W = static only)", J.feasible),
                        ("live states (MAXN/50W x GPU clock, +EMC cap*)", J.feasible & J.live)]:
        print(f"\n=== {space} ===")
        for eps in a.eps:
            ok = J[mask & (J.err <= eps)]
            pick = {}
            for ph in PHASES:
                s = ok[ok.phase == ph]
                if len(s):
                    b = s.loc[s.P_W.idxmin()]
                    pick[ph] = b
            # best single static config meeting eps in every phase
            cfg_ok = ok.groupby(["tag", "k", "ta"]).phase.nunique()
            full = cfg_ok[cfg_ok == len(PHASES)].index
            static = None
            if len(full):
                cand = J[J.set_index(["tag", "k", "ta"]).index.isin(full)].drop_duplicates(["tag", "k", "ta"])
                static = cand.loc[cand.P_W.idxmin()]
            print(f"\n eps = {eps}")
            for ph in PHASES:
                if ph in pick:
                    b = pick[ph]
                    star = "*" if b.emc else ""
                    print(f"   {ph:<9} {b.tag + star:<26} K={b.k:<2} T_a={b.ta:<2} d={b.d:<2} "
                          f"err={b.err:.4f}  P={b.P_W:5.2f} W")
                else:
                    print(f"   {ph:<9} no feasible config meets eps")
            if static is not None and len(pick) == len(PHASES):
                p_phase = sum(w[ph] * pick[ph].P_W for ph in PHASES)
                print(f"   best static: {static.tag} K={static.k} T_a={static.ta}  P={static.P_W:.2f} W"
                      f"   | per-phase weighted P={p_phase:.2f} W  -> saving "
                      f"{100 * (1 - p_phase / static.P_W):.1f}% (before switching cost)")
            elif static is None:
                print("   no single static config meets eps in every phase")
    print(f"\nwrote {a.out}  (* = EMC-cap state; EMC switch time not measured yet)")


if __name__ == "__main__":
    main()
