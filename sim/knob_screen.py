r"""Screen the algorithmic knobs for latency and divergence, without running rollouts.

WHY A SCREEN AND NOT ROLLOUTS. The staleness sweep (results/staleness.csv) measured the thing
that now dominates every knob decision: success is 7/10 at d=0, 4/10 at d=2, and **0/10 at every
d >= 5**. Measured latency at K=1 is ~305 ms, which at dt=50 ms is d=7 -- already past the cliff.
So at the real operating point the policy does not work at all, and the only question worth asking
of a candidate knob is:

    does it move L enough to put d back under the cliff (L <= 100 ms for d <= 2)?

That is a latency question. It needs one frozen observation, not 10 episodes, and it answers in
seconds per cell instead of minutes. Rollouts are then spent only on the survivors.

WHY CELLS ARE INTERLEAVED. The first version of this script measured each cell to completion
before moving on, and the table was worthless: over fifteen cells the reference cell drifted from
304 ms to 610 ms and the fitted per-step cost came out non-monotonic in resolution. Sustained MPS
load throttles, so elapsed time inside a long run is itself a variable, and measuring cells in
sequence aliases that drift onto the knob. Cells are therefore visited round-robin for `--rounds`
passes and each cell's latency is the median across passes, with the inter-quartile range
reported beside it. Drift then lands on every cell equally instead of on the ones measured last,
and the IQR says whether the median can be believed at all. The first pass is discarded: a change
of `resize_imgs_with_padding` changes tensor shapes, and the first call at a new shape pays kernel
compilation.

WHAT `dev_*` IS AND IS NOT. The deviation columns compare each cell's chunk against the reference
cell's chunk (512 px, both cameras) in the policy's own normalized action space, with sampling
noise averaged out over `--samples` and the same noise draws reused across cells. It is an
`e_joint`-style self-consistency metric, and CLAUDE.md's warning about those applies in full: it
cannot tell a good action from a confident wrong one, so a SMALL deviation proves nothing. It is
read in one direction only -- a LARGE deviation means the knob changed what the policy does, which
is grounds to expect a rollout to move and no grounds at all to predict which way. Treat it as a
tripwire, not as a ranking.

Latency here is MPS on this Mac, not the Jetson. The absolute numbers do not transfer; the
*ratios* between cells are what the knob decision rests on, and the Jetson grid re-measures the
survivors (G8).

  LIBERO_CONFIG_PATH=.libero .venv/bin/python knob_screen.py
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from lerobot.sim.integrations.libero import LiberoEnv, _get_suite
from libero_rollout import CAMS, RES, check_out_header, load_policy, sync, to_batch

DT_MS = 1000.0 / 20.0        # LIBERO runs at 20 Hz

FIELDS = ["device", "res", "cameras", "vlm_layers", "rounds", "samples", "l_k1_ms", "l_k1_iqr_ms",
          "l_k5_ms", "prefix_ms", "per_step_ms", "d_k1", "dev_rms", "dev_pos", "dev_rot",
          "dev_grip", "dev_x_floor", "task"]


def chunk(policy, batch, device):
    """One model call, returning the whole chunk in model (normalized, unpadded) space."""
    with torch.inference_mode():
        out = policy.predict_action_chunk(batch)
    sync(device)
    return out.squeeze(0).float().cpu().numpy()


def timed(policy, batch, device):
    t0 = time.perf_counter()
    chunk(policy, batch, device)
    return (time.perf_counter() - t0) * 1000.0


def mean_chunk(policy, batch, device, samples):
    """Mean chunk over repeated samples, to average out flow-matching noise."""
    return np.mean([chunk(policy, batch, device) for _ in range(samples)], axis=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--task-id", type=int, default=0)
    p.add_argument("--res", type=int, nargs="+", default=[512, 256, 128],
                   help="resize_imgs_with_padding; 512 is the checkpoint's own setting and the "
                        "reference cell. This is the knob that moves the VLM prefix, because "
                        "SmolVLM2's vision tokens scale with resolution.")
    p.add_argument("--cameras", nargs="+", default=["both", "agentview", "wrist"],
                   choices=list(CAMS))
    p.add_argument("--ta", type=int, default=10,
                   help="deviation is measured over the first T_a actions, the ones executed")
    p.add_argument("--rounds", type=int, default=5,
                   help="interleaved passes over all cells; the first is discarded as warm-up, "
                        "so this must be at least 3 for a median and an IQR")
    p.add_argument("--samples", type=int, default=4, help="chunks averaged for the deviation")
    p.add_argument("--warmup", type=int, default=40,
                   help="env steps before freezing the observation, so it is mid-reach rather "
                        "than the trivial t=0 pose")
    p.add_argument("--vlm-layers", type=int, default=0,
                   help="truncate the VLM and action expert to the first N layers (0 = all 16). "
                        "The depth knob: it is the only one that scales BOTH the prefix and the "
                        "per-step expert cost. One value per invocation, recorded in the CSV.")
    p.add_argument("--device", default="mps")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--out", default="results/knob_screen.csv")
    a = p.parse_args()
    if a.rounds < 3:
        raise SystemExit("--rounds must be >= 3: one is discarded as warm-up and a median of "
                         "fewer than two measurements has no IQR.")

    suite = _get_suite(a.suite)
    task = suite.get_task(a.task_id)
    env = LiberoEnv(task_suite=suite, task_id=a.task_id, task_suite_name=a.suite,
                    obs_type="pixels_agent_pos", observation_width=RES, observation_height=RES,
                    episode_index=0)
    obs, _ = env.reset(seed=a.seed)

    policy, pre, post = load_policy(1, a.ta, a.device, vlm_layers=a.vlm_layers or None)
    ref_res = policy.config.resize_imgs_with_padding

    # Drive the reference configuration forward so the frozen observation is a realistic mid-task
    # one. Every cell is then screened on the same input, which is what makes them comparable.
    for _ in range(a.warmup):
        with torch.inference_mode():
            act = post(policy.select_action(pre(to_batch(obs, task.language))))
        obs, _, term, _, _ = env.step(act.squeeze(0).cpu().numpy())
        if term:
            break
    env.close()

    base = pre(to_batch(obs, task.language))
    cells = [(res, cams) for cams in a.cameras for res in a.res]
    batches = {c: {k: v for k, v in base.items() if k not in CAMS[c[1]]} for c in cells}
    print(f"{a.suite}[{a.task_id}] {task.language}")
    print(f"frozen observation after {a.warmup} steps; checkpoint resize={tuple(ref_res)}, "
          f"image keys present: {sorted(k for k in base if k.startswith('observation.images'))}")
    print(f"target: L <= {2 * DT_MS:.0f} ms, i.e. d <= 2, the largest delay that scored above "
          f"zero in results/staleness.csv")
    print(f"{len(cells)} cells x {a.rounds} interleaved rounds (first discarded)\n")

    # --- timing: round-robin so throttling drift lands on every cell equally ---
    lat = {c: {1: [], 5: []} for c in cells}
    for rnd in range(a.rounds):
        for c in cells:
            policy.config.resize_imgs_with_padding = (c[0], c[0])
            for k in (1, 5):
                policy.config.num_steps = k
                t = timed(policy, batches[c], a.device)
                if rnd:                        # round 0 is warm-up for this shape
                    lat[c][k].append(t)
        print(f"  round {rnd}{' (warm-up, discarded)' if not rnd else ''} done")

    # --- deviation: a separate pass, so its allocations cannot pollute the timings ---
    policy.config.num_steps = 1
    means = {}
    for c in cells:
        policy.config.resize_imgs_with_padding = (c[0], c[0])
        torch.manual_seed(a.seed)              # common random numbers across cells
        means[c] = mean_chunk(policy, batches[c], a.device, a.samples)[:a.ta]
    ref_cell = cells[0]
    policy.config.resize_imgs_with_padding = (ref_cell[0], ref_cell[0])
    # Sample the reference a second time for the noise floor: a deviation smaller than the
    # policy's own sampling spread is not a knob effect, and without the floor the dev column
    # has no threshold and so is not a tripwire.
    second = mean_chunk(policy, batches[ref_cell], a.device, a.samples)[:a.ta]
    floor = float(np.sqrt(((means[ref_cell] - second) ** 2).mean()))
    policy.config.resize_imgs_with_padding = ref_res
    policy.config.num_steps = 1

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    check_out_header(out, FIELDS)
    new = not out.exists()
    f = out.open("a", newline="")
    w = csv.DictWriter(f, FIELDS)
    if new:
        w.writeheader()

    print(f"\n{'res':>5} {'cameras':>10} {'L(K=1)':>8} {'iqr':>6} {'L(K=5)':>8} {'prefix':>8} "
          f"{'/step':>7} {'d':>3} {'dev':>8} {'xfloor':>7} {'dev_grip':>9}")
    rows = []
    for c in cells:
        res, cams = c
        l1 = float(np.median(lat[c][1]))
        l5 = float(np.median(lat[c][5]))
        iqr = float(np.subtract(*np.percentile(lat[c][1], [75, 25])))
        # L = prefix + per_step * K, solved from the two measured points. The decomposition is
        # the whole reason this screen exists: a knob only matters if it moves `prefix`.
        per_step = (l5 - l1) / 4.0
        prefix = l1 - per_step
        dev = means[c] - means[ref_cell]
        d = int(np.ceil(l1 / DT_MS))
        row = dict(device=a.device, res=res, cameras=cams,
                   vlm_layers=a.vlm_layers or 16, rounds=a.rounds - 1,
                   samples=a.samples, l_k1_ms=round(l1, 1), l_k1_iqr_ms=round(iqr, 1),
                   l_k5_ms=round(l5, 1), prefix_ms=round(prefix, 1),
                   per_step_ms=round(per_step, 2), d_k1=d,
                   dev_rms=round(float(np.sqrt((dev ** 2).mean())), 4),
                   dev_pos=round(float(np.abs(dev[:, :3]).mean()), 4),
                   dev_rot=round(float(np.abs(dev[:, 3:6]).mean()), 4),
                   dev_grip=round(float(np.abs(dev[:, 6]).mean()), 4),
                   dev_x_floor=round(float(np.sqrt((dev ** 2).mean()) / max(floor, 1e-9)), 2),
                   task=task.language)
        w.writerow(row)
        rows.append(row)
        print(f"{res:>5} {cams:>10} {l1:>8.1f} {iqr:>6.1f} {l5:>8.1f} {prefix:>8.1f} "
              f"{per_step:>7.2f} {d:>3} {row['dev_rms']:>8.4f} {row['dev_x_floor']:>7.2f} "
              f"{row['dev_grip']:>9.4f}{'   <- feasible' if d <= 2 else ''}")
    f.close()

    # Self-check on the decomposition rather than on the knob: a negative per-step cost or a
    # prefix above the measured total means the two timing points are noise, not a line, and
    # every prefix number in the table is then meaningless.
    bad = [r for r in rows if r["per_step_ms"] <= 0 or r["prefix_ms"] <= 0]
    assert not bad, f"L = prefix + per_step*K did not hold in {len(bad)} cells: {bad[:2]}"

    noisy = [r for r in rows if r["l_k1_iqr_ms"] > 0.25 * r["l_k1_ms"]]
    print(f"\nsampling noise floor (reference against itself, {a.samples} samples each half): "
          f"{floor:.4f}")
    if noisy:
        print(f"WARNING: {len(noisy)} of {len(rows)} cells have an IQR above 25% of their median "
              f"latency. Throttling is not cancelling; raise --rounds or run fewer cells.")
    feasible = [r for r in rows if r["d_k1"] <= 2]
    print(f"\n=== verdict ===\n  {len(feasible)} of {len(rows)} cells reach d <= 2 "
          f"(L <= {2 * DT_MS:.0f} ms)")
    for r in sorted(rows, key=lambda r: r["l_k1_ms"])[:5]:
        print(f"    res={r['res']:<4} cameras={r['cameras']:<10} L={r['l_k1_ms']:6.1f} ms  "
              f"d={r['d_k1']}  dev={r['dev_rms']:.4f} ({r['dev_x_floor']:.1f}x floor)")
    print("  dev is a tripwire, not a ranking: large means broken, small proves nothing.")
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
