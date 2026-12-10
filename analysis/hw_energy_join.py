r"""Energy per successful task for each Jetson power state, from sim rollouts + the hardware table.

The two-stage join, closed-loop version. The sim gives success, episode length and stalls as a
function of delay d (and K, T_a). The board gives latency and power as a function of hardware
state. A hardware state maps to exactly one d (sim/hw_table.py), so its rollouts are the sim's
rollouts at that d, re-costed with that state's latency and power:

    E_compute(episode) = P_busy * (n_infer * L) + P_idle * (wall time - busy time)
    E_succ             = sum over episodes of E / number of successes

This is where the coupling the project is about lives now. Success is flat in d up to the roof,
but episode LENGTH is not: a slower clock means a larger d, longer episodes and more joules per
success. So a state that draws fewer watts can still lose on E_succ.

Only aligned-time-base rollouts are used for d > 0 (RtcPolicy, `--rtc guided --rtc-schedule ZEROS`,
which at K=1 is plain sampling executing chunk indices d..d+T_a-1). The naive QueuedPolicy rows
in results/staleness.csv replay stale actions and are excluded (docs/checkpoint_2026-11-30.md).
At d=0 both models are the same, so plain rows count.

  python analysis/hw_energy_join.py sim/results/*.csv --k 1 --ta 10
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
from hw_table import DT_MS_SIM, D_ROOF, annotate, compute_energy_j, load_smolvla  # noqa: E402

DEFAULT_KNOBS = dict(res=512, cameras="both", vlm_layers=16)


def wilson(s, n, z=1.96):
    if n == 0:
        return (math.nan, math.nan)
    p = s / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def load_sim(paths):
    frames = []
    for p in paths:
        d = pd.read_csv(p)
        d["src"] = Path(p).name
        # Early result files predate the knob/async columns; their rows are the defaults.
        for c, v in dict(DEFAULT_KNOBS, rtc="off", rtc_sched="", d=0, stall_steps=0,
                         e_actuator_j=np.nan).items():
            if c not in d:
                d[c] = v
        frames.append(d)
    s = pd.concat(frames, ignore_index=True)
    for c, v in DEFAULT_KNOBS.items():
        s = s[s[c].astype(str) == str(v)]
    aligned = (s.rtc == "guided") & (s.rtc_sched.fillna("") == "ZEROS")
    sync = (s.rtc.fillna("off") == "off") & (s.d == 0)
    s = s[aligned | sync].copy()
    s["total_steps"] = s.steps + s.stall_steps.fillna(0)
    return s


def boot_esucc(e, ok, reps=2000, seed=0):
    """Percentile bootstrap over episodes for sum(E) / sum(success)."""
    rng = np.random.default_rng(seed)
    n = len(e)
    out = []
    for _ in range(reps):
        i = rng.integers(0, n, n)
        s = ok[i].sum()
        if s:
            out.append(e[i].sum() / s)
    if len(out) < reps * 0.9:   # too many all-fail resamples to trust the interval
        return (math.nan, math.nan)
    return tuple(np.percentile(out, [2.5, 97.5]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sim", nargs="+", help="sim result CSVs (libero_rollout.py output)")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--ta", type=int, default=10)
    ap.add_argument("--engine", default="tensorrt", choices=["tensorrt", "pytorch"])
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "results/hw_energy_join.csv"))
    a = ap.parse_args()

    sim = load_sim(a.sim)
    sim = sim[(sim.suite == a.suite) & (sim.task_id == a.task_id) &
              (sim.k == a.k) & (sim.ta == a.ta)]
    have = sorted(int(x) for x in sim.d.unique())

    hw = load_smolvla()
    hw = hw[(hw.engine == a.engine) & (hw.k == a.k) & hw.pinned]
    hw = annotate(hw, a.ta)

    print(f"{a.suite}[{a.task_id}]  SmolVLA {a.engine}  K={a.k}  T_a={a.ta}  dt={DT_MS_SIM:.0f} ms")
    print(f"sim cells available at d = {have}  (aligned time base; d=0 = synchronous)\n")

    rows, missing = [], set()
    for _, h in hw.iterrows():
        cell = sim[sim.d == h.d]
        if cell.empty:
            missing.add(int(h.d))
            rows.append(dict(tag=h.tag, live=h.live, L_med=h.L_med, d=h.d, P_avg=h.P_avg, n=0))
            continue
        e_c = np.array([compute_energy_j(r.n_infer, h.L_med, r.total_steps, h.P_busy, h.P_idle)
                        for r in cell.itertuples()])
        e_a = cell.e_actuator_j.to_numpy(float)
        ok = cell.success.to_numpy(int)
        n, s = len(ok), int(ok.sum())
        lo, hi = wilson(s, n)
        esc = e_c.sum() / s if s else math.nan
        est = (e_c + e_a).sum() / s if s else math.nan
        blo, bhi = boot_esucc(e_c, ok)
        rows.append(dict(tag=h.tag, live=h.live, L_med=h.L_med, d=h.d, P_avg=h.P_avg, n=n,
                         succ=s, p=s / n, p_lo=lo, p_hi=hi,
                         steps_ok=cell[cell.success == 1].total_steps.median(),
                         E_comp_ep=e_c.mean(), E_succ_comp=esc, E_succ_comp_lo=blo,
                         E_succ_comp_hi=bhi, E_succ_total=est))
    r = pd.DataFrame(rows).sort_values(["E_succ_comp", "P_avg"])
    pd.set_option("display.width", 220)
    show = ["tag", "live", "L_med", "d", "P_avg", "n", "succ", "p_lo", "p_hi", "steps_ok",
            "E_comp_ep", "E_succ_comp", "E_succ_comp_lo", "E_succ_comp_hi", "E_succ_total"]
    print(r[[c for c in show if c in r]].round(2).to_string(index=False))
    if missing:
        print(f"\nno sim rollouts yet at d = {sorted(missing)}; those states are unscored. Run e.g.\n"
              + "\n".join(f"  libero_rollout.py --k {a.k} --ta {a.ta} --rtc guided --rtc-schedule ZEROS "
                          f"--async-delay {int(d * DT_MS_SIM)} --episodes 50 --seed 1000"
                          for d in sorted(missing)))
    over = hw[~hw.under_roof]
    if len(over):
        print(f"\nover the d<={D_ROOF} roof (expect ~0% success): {sorted(over.tag)}")
    r.round(4).to_csv(a.out, index=False)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
