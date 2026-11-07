"""Pilot comparison: power of each tuning strategy at a worst-phase error budget, from join_table.csv.

  Static-Max      MAXN at 1300 MHz, K=16, T_a=16 (what you get by default)
  Algorithm only  MAXN at 1300 MHz, best K and T_a
  Hardware only   K=16, T_a=16, best power state
  Joint static    best (state, K, T_a) together
A config qualifies if it is feasible (no stall) and its worst-phase error is <= eps. Power = average
module power over a chunk (tegrastats AGX_MODULE). EMC-cap states are excluded (switch time unmeasured).

  python analysis/baselines.py --join results/join_table.csv --eps 0.06
"""
import argparse

import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--join", default="results/join_table.csv")
    p.add_argument("--eps", type=float, nargs="+", default=[0.06])
    p.add_argument("--max-tag", default="MAXN_gpu1300")
    p.add_argument("--live-only", action="store_true", help="only states a runtime controller can switch to")
    a = p.parse_args()
    j = pd.read_csv(a.join)
    j = j[~j.emc.astype(bool)]
    if a.live_only:
        j = j[j.live.astype(bool)]
    cfg = j.groupby(["tag", "k", "ta"]).agg(P_W=("P_W", "first"), feasible=("feasible", "first"),
                                             d=("d", "first"), worst=("err", "max")).reset_index()
    base = cfg[(cfg.tag == a.max_tag) & (cfg.k == 16) & (cfg.ta == 16)].iloc[0]
    print(f"Static-Max {a.max_tag} K=16 Ta=16: {base.P_W:.2f} W, worst-phase error {base.worst:.3f}, d={base.d}")
    for eps in a.eps:
        ok = cfg[cfg.feasible.astype(bool) & (cfg.worst <= eps)]
        print(f"\neps = {eps}")
        for name, sub in [("Algorithm only", ok[ok.tag == a.max_tag]),
                          ("Hardware only", ok[(ok.k == 16) & (ok.ta == 16)]),
                          ("Joint static", ok)]:
            if len(sub):
                b = sub.sort_values("P_W").iloc[0]
                print(f"  {name:<15} {b.tag:<18} K={b.k:<2} Ta={b.ta:<2} {b.P_W:6.2f} W  worst {b.worst:.3f}  "
                      f"({(1 - b.P_W / base.P_W) * 100:.0f}% less power than Static-Max)")
            else:
                print(f"  {name:<15} none meets the budget")


if __name__ == "__main__":
    main()
