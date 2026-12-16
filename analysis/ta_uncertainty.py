"""Uncertainty on the chunk-length saving, the T_a=20 power-state contrast, and phase durations.

Supports four statements in the paper that the point-estimate graders do not print:
  1. the 95% paired-bootstrap interval on the T_a=10 -> 20 saving at d=4
  2. the saving when the T_a=10 baseline pools all four runs of that setting (n=200)
  3. d=2 against d=4 at T_a=20 (is H1 resolved away from T_a=10?)
  4. median grasp and transport durations in successful episodes

Pairing stays inside each seed block: the bootstrap resamples initial states within a block.
RUN: python3 analysis/ta_uncertainty.py     (needs pandas and numpy)
"""
import math
import pathlib

import numpy as np
import pandas as pd

R = pathlib.Path(__file__).resolve().parent.parent / "sim" / "results"
DT_MS, N_BOOT = 50, 20000
E_OK, E_FAIL, STEPS_OK, STEPS_FAIL = 125.0, 400.0, 80, 285      # as in e_succ_frontier.py
STATES = {"MAXN_gpu408": (178.2, 14.32, 7.62),                  # L ms, P_busy W, P_idle W
          "MAXN_gpu1300_emccap2133": (96.2, 27.41, 8.43)}       # results/smolvla_hw_table.csv


def e_succ(p, ta, state):
    lat, busy, idle = STATES[state]
    chunk = (busy * lat + idle * (ta * DT_MS - lat)) / 1000
    ok = E_OK + chunk * math.ceil(STEPS_OK / ta)
    fail = E_FAIL + chunk * math.ceil(STEPS_FAIL / ta)
    return (p * ok + (1 - p) * fail) / p


def cell(name, ta, delay, **kw):
    d = pd.read_csv(R / f"{name}.csv")
    d = d[(d.task_id == 0) & (d.ta == ta) & (d.delay_ms == delay)]
    for k, v in kw.items():
        d = d[d[k] == v]
    assert len(d) == 50, (name, ta, delay, len(d))
    return d.sort_values("init_state").success.to_numpy()


def boot(base, treat, f):
    """base, treat: lists of paired 50-episode blocks. f(p_base, p_treat) -> relative change."""
    rng, out = np.random.default_rng(0), []
    for _ in range(N_BOOT):
        idx = [rng.integers(0, 50, 50) for _ in base]
        out.append(f(np.mean([b[i].mean() for b, i in zip(base, idx)]),
                     np.mean([t[i].mean() for t, i in zip(treat, idx)])))
    return np.percentile(out, [2.5, 97.5])


def mcnemar(a, b):
    x, y = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n = x + y
    return x, y, min(1.0, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)


def main():
    g = "MAXN_gpu408"
    t10 = [cell("staleness_split", 10, 200), cell("ta_harden", 10, 200)]
    t20 = [cell("staleness_split", 20, 200), cell("phase_horizon", 20, 200, phase_ta_hi="none")]
    p10, p20 = np.mean(t10), np.mean(t20)
    save = lambda a, b: e_succ(b, 20, g) / e_succ(a, 10, g) - 1
    lo, hi = boot(t10, t20, save)
    print(f"1. T_a 10->20 at d=4: {p10:.0%} -> {p20:.0%}, E_succ {e_succ(p10, 10, g):.0f} -> "
          f"{e_succ(p20, 20, g):.0f} J, {save(p10, p20):+.1%}  95% [{lo:+.1%}, {hi:+.1%}]")

    runs = t10 + [cell("hw_sweep", 10, 200), cell("h1_confirm", 10, 200)]
    p = np.mean(runs)
    print(f"2. T_a=10, d=4 by run: {[f'{r.mean():.0%}' for r in runs]}; pooled {p:.0%} (n=200), "
          f"{e_succ(p, 10, g):.0f} J, saving {save(p, p20):+.1%}")

    d2 = [cell("staleness_split", 20, 100), cell("rtc_schedule", 20, 100, rtc_sched="ZEROS")]
    d4 = [cell("staleness_split", 20, 200), cell("rtc_schedule", 20, 200, rtc_sched="ZEROS")]
    rel = lambda a, b: e_succ(b, 20, "MAXN_gpu1300_emccap2133") / e_succ(a, 20, g) - 1
    lo, hi = boot(d4, d2, rel)
    x, y, pv = mcnemar(np.concatenate(d2), np.concatenate(d4))
    print(f"3. T_a=20, d=2 vs d=4: {np.mean(d2):.0%} vs {np.mean(d4):.0%} (n=100), {x}-{y}, p={pv:.2f}; "
          f"E_succ {rel(np.mean(d4), np.mean(d2)):+.1%}  95% [{lo:+.1%}, {hi:+.1%}]")

    h = pd.read_csv(R / "h1_confirm.csv")
    h = h[h.success == 1]
    ph = pd.DataFrame([{k: int(v) * DT_MS for k, v in (s.split(":") for s in r.split("|"))}
                       for r in h.phase_steps])
    print(f"4. median phase duration, successful episodes of h1_confirm.csv (n={len(h)}): "
          f"grasp {ph.grasp.median():.0f} ms, transport {ph.transport.median():.0f} ms")


if __name__ == "__main__":
    main()
