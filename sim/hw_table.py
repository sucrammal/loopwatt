r"""Hardware table for the sim: Jetson power state -> latency L -> delay steps d -> compute energy.

The sim (libero_rollout.py) decides SUCCESS for a given delay d. The board decides LATENCY and
POWER for a given hardware state. This module is the bridge: it turns a measured hardware state
into the d the sim should run at, and turns a finished rollout back into the compute energy that
state would have spent on it.

    hardware state (tag, engine, K) --[measured grid]--> L_med, P_busy, P_idle
    L_med --[d = ceil(L / dt), dt = 50 ms]--> which sim cell to read success / steps from
    sim rollout (steps, stalls, n_infer) + (L, P_busy, P_idle) --> compute joules for that episode

Only the board's own inference time ever feeds d. Network round trips are a property of this
testbed, not of a robot, so RemotePolicy's rtt_ms / net_ms never enter (docs/jetson_sim_bridge.md).

SOURCE TABLES
  smolvla   results/smolvla_feasibility.csv  SmolVLA on the AGX (Nov 4): 10 power states x
            K in {1,2,4,10} x {stock PyTorch, TensorRT action expert}, 2 cameras, busy and idle
            power on AGX_MODULE. smolvla_base weights on synthetic inputs; same architecture as the
            LIBERO checkpoint the sim runs, so latency should transfer, but that is checkpoint plan
            step 2 (measure L(K=1) on the AGX with the LIBERO checkpoint) and is not yet verified.
            One run per cell, no replicates.
  dp        results/chunk_bench.csv          Diffusion Policy, both boards, via grid_defects.
            Not the policy in the sim yet; here for when the LIBERO diffusion policy exists.

  python sim/hw_table.py                      # SmolVLA table, writes results/smolvla_hw_table.csv
  python sim/hw_table.py --ta 10 --k 1        # one (K, T_a) slice
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DT_MS_SIM = 1000.0 / 20.0   # LIBERO control period
DT_MS_RIG = 1000.0 / 30.0   # the real arm's control period, which the DP grid was measured at
D_ROOF = 10                 # aligned staleness roof found in sim (docs/checkpoint_2026-11-30.md)

ENGINES = {"pytorch": "native", "tensorrt": "trt_fp16_expert"}


def delay_steps(latency_ms, dt_ms=DT_MS_SIM):
    """d = ceil(L / dt): control steps between launching inference and its chunk landing."""
    return int(math.ceil(float(latency_ms) / dt_ms - 1e-9))


def compute_energy_j(n_infer, latency_ms, total_steps, p_busy_w, p_idle_w, dt_ms=DT_MS_SIM):
    """Board energy for one episode under the async model.

    The board is busy for L per inference and idles the rest of the episode. total_steps must
    include stall (hold) steps: the board is still drawing idle power while the arm holds. If the
    pipeline is saturated (d > T_a) busy time can exceed wall time; it is capped, since the board
    cannot be more than 100% busy.
    """
    wall_s = total_steps * dt_ms / 1000.0
    busy_s = min(wall_s, n_infer * latency_ms / 1000.0)
    return p_busy_w * busy_s + p_idle_w * (wall_s - busy_s)


# Each board reports a different module rail, so the power column name follows the board. The
# two are NOT comparable: AGX_MODULE omits the 0x41 chip's rail, and the Nano's VDD_IN includes
# the carrier board. Latency is comparable; watts are not. See docs/nano_results.md.
SMOLVLA_CSV = {"agx_orin": ("results/smolvla_feasibility.csv", "AGX_MODULE"),
               "orin_nano": ("results/smolvla_feasibility_nano.csv", "VDD_IN")}


def load_smolvla(board="agx_orin", cams=2, path=None):
    """(tag, engine, k) -> L_med, L_p90, P_busy, P_idle for SmolVLA on one board."""
    rel, rail = SMOLVLA_CSV[board]
    d = pd.read_csv(path or ROOT / rel)
    d = d[(d.cams == cams) & d.run.str.startswith("chunk_k")].copy()
    d["engine"] = d.dtype.map({v: k for k, v in ENGINES.items()})
    d["k"] = d.run.str.replace("chunk_k", "", regex=False).astype(int)
    t = (d.groupby(["tag", "engine", "k"])
         .agg(L_med=("lat_med_ms", "median"), L_p90=("lat_p90_ms", "median"),
              P_busy=(f"busy_{rail}_mW", "median"), P_idle=(f"idle_{rail}_mW", "median"),
              n=("lat_med_ms", "size"))
         .reset_index())
    t[["P_busy", "P_idle"]] /= 1000.0
    t["board"] = board
    t["policy"] = "smolvla"
    # 'unpinned' is the governor, not a state a controller would choose; keep it but flag it.
    t["pinned"] = ~t.tag.str.contains("unpinned")
    # MAXN and MODE_50W switch live; EMC caps are live too, but their switch time is unmeasured.
    t["live"] = t.tag.str.match(r"^(MAXN|MODE_50W)")
    return t


def load_dp(path=ROOT / "results/chunk_bench.csv", board="agx_orin",
            engine="tensorrt_fp16", resize="none_crop432x576", horizon=64):
    """(tag, k) -> L_med, L_p99, P_busy, P_idle for Diffusion Policy, one board."""
    sys.path.insert(0, str(ROOT / "analysis"))
    from grid_defects import clean_df, select_board_df

    g = select_board_df(clean_df(pd.read_csv(path)), board)
    g = g[(g.engine == engine) & (g.resize == resize) & (g.horizon == horizon)]
    busy = (g[g.run == "busy"].groupby(["tag", "k"])
            .agg(L_med=("lat_med_ms", "median"), L_p90=("lat_p99_ms", "median"),
                 P_busy=("p_mw", "median"), n=("lat_med_ms", "size")).reset_index())
    idle = g[g.run == "idle"].groupby("tag").agg(P_idle=("p_mw", "median")).reset_index()
    t = busy.merge(idle, on="tag", how="left")
    t[["P_busy", "P_idle"]] /= 1000.0
    t["k"] = t.k.astype(int)
    t["engine"] = engine
    t["board"] = board
    t["policy"] = "diffusion"
    t["pinned"] = True
    t["live"] = t.tag.str.match(r"^(MAXN|MODE_50W)") if board == "agx_orin" else True
    return t


def annotate(t, ta, dt_ms=DT_MS_SIM, d_roof=D_ROOF):
    """Add d, stalls per chunk, average power at this T_a, and whether d is under the roof."""
    t = t.copy()
    t["ta"] = ta
    t["d"] = [delay_steps(x, dt_ms) for x in t.L_med]
    t["d_p90"] = [delay_steps(x, dt_ms) for x in t.L_p90]
    t["stall_per_chunk"] = np.maximum(0, t.d - ta)
    chunk_ms = ta * dt_ms
    period = np.maximum(chunk_ms, t.L_med)
    t["P_avg"] = (t.P_busy * t.L_med + t.P_idle * np.maximum(0, chunk_ms - t.L_med)) / period
    # Joules per executed action: what a stall really costs, since the task takes longer.
    t["J_per_action"] = t.P_avg * period / 1000.0 / ta
    t["under_roof"] = t.d <= d_roof
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="smolvla", choices=["smolvla", "dp"])
    ap.add_argument("--board", default="agx_orin", choices=["agx_orin", "orin_nano"])
    ap.add_argument("--k", type=int, nargs="*", default=None)
    ap.add_argument("--ta", type=int, default=10)
    ap.add_argument("--dt-ms", type=float, default=DT_MS_SIM)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    t = load_smolvla(board=a.board) if a.policy == "smolvla" else load_dp(board=a.board)
    if a.k:
        t = t[t.k.isin(a.k)]
    t = annotate(t, a.ta, a.dt_ms)
    t = t.sort_values(["engine", "k", "J_per_action"])
    cols = ["tag", "engine", "k", "L_med", "d", "d_p90", "stall_per_chunk", "P_busy", "P_idle",
            "P_avg", "J_per_action", "under_roof", "live"]
    pd.set_option("display.width", 200)
    print(f"{a.policy}, T_a={a.ta}, dt={a.dt_ms:.1f} ms, roof d<={D_ROOF}\n")
    print(t[cols].round(3).to_string(index=False))
    need = (t[t.under_roof & t.pinned].groupby(["engine", "k"]).d.unique()
            .apply(lambda v: sorted(int(x) for x in v)))
    print("\nsim cells these states need (engine, K -> distinct d under the roof):")
    print(need.to_string())
    # The filename has to carry the board, not just the policy. It used to carry only the policy,
    # so `--board orin_nano` silently overwrote the AGX table with 16 Nano rows -- the AGX is the
    # canonical table every headline number is read from, and nothing warned. Matches the input
    # convention (results/smolvla_feasibility_nano.csv), and keeps the AGX path unchanged so
    # downstream readers of results/smolvla_hw_table.csv do not move.
    suffix = {"agx_orin": "", "orin_nano": "_nano"}[a.board]
    out = a.out or (ROOT / f"results/{a.policy}_hw_table{suffix}.csv")
    t.round(4).to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
