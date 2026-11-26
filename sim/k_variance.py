r"""Why does success fall as K rises? Two testable explanations, neither needing a rollout.

Observed, both published and reproduced here: online success DROPS as `num_steps` (K) rises.
That is backwards if you expect more compute to buy more accuracy, and it undercuts the premise
that K is an accuracy/energy trade. Two candidate mechanisms:

  H-B  FIDELITY.  At K=1 a single full-length Euler step from pure noise lands near the
       CONDITIONAL MEAN of the action distribution. Larger K actually integrates the flow and
       lands on a genuine SAMPLE. For behaviour cloning on near-unimodal demonstrations the mean
       is the right action and a sample is the mean plus noise -- and in closed loop that noise
       compounds, because a slightly-off action changes the next observation.
       Prediction: variance ACROSS repeated samples rises with K.

  H-E  SMOOTHNESS.  SmolVLA generates all 50 chunk actions jointly, so more sampling steps means
       more variation ALONG the chunk. A jerkier trajectory tracks worse under OSC and knocks
       objects over.
       Prediction: jerk WITHIN a chunk rises with K.

They are not exclusive and may be the same effect seen from two sides. Either way, if variance is
what K buys, K is not an accuracy knob for this policy family and the controller needs a
different one.

  LIBERO_CONFIG_PATH=.libero .venv/bin/python k_variance.py --samples 8
"""

import argparse

import numpy as np
import torch

from lerobot.sim.integrations.libero import LiberoEnv, _get_suite, canonical_observation
from libero_rollout import REPO, RES, load_policy, to_batch


def sample_chunk(policy, pre, post, batch, chunk_size, device):
    """One full chunk from one model call, using only the public queue API."""
    policy.reset()
    acts = []
    with torch.inference_mode():
        for _ in range(chunk_size):
            acts.append(post(policy.select_action(pre(batch))).squeeze(0).cpu().numpy())
    if device == "mps":
        torch.mps.synchronize()
    return np.stack(acts)          # (chunk, 7)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--task-id", type=int, default=0)
    p.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8, 10])
    p.add_argument("--samples", type=int, default=8, help="repeated chunks per K, same observation")
    p.add_argument("--warmup", type=int, default=40,
                   help="env steps before freezing the observation, so it is mid-reach rather "
                        "than the trivial t=0 pose")
    p.add_argument("--device", default="mps")
    a = p.parse_args()

    suite = _get_suite(a.suite)
    task = suite.get_task(a.task_id)
    env = LiberoEnv(task_suite=suite, task_id=a.task_id, task_suite_name=a.suite,
                    obs_type="pixels_agent_pos", observation_width=RES, observation_height=RES,
                    episode_index=0)
    obs, _ = env.reset()

    # Drive a few steps with a real policy so the frozen observation is a realistic mid-task one.
    pol, pre, post = load_policy(1, 1, a.device)
    for _ in range(a.warmup):
        with torch.inference_mode():
            act = post(pol.select_action(pre(to_batch(obs, task.language))))
        obs, _, term, _, _ = env.step(act.squeeze(0).cpu().numpy())
        if term:
            break
    batch = to_batch(obs, task.language)
    chunk_size = int(pol.config.chunk_size)
    print(f"{a.suite}[{a.task_id}] frozen observation after {a.warmup} steps; "
          f"chunk_size={chunk_size}, {a.samples} samples per K\n")

    print(f"{'K':>3} {'across-sample sd':>18} {'pos sd':>9} {'rot sd':>9} {'grip sd':>9} "
          f"{'jerk':>10}")
    rows = []
    for k in a.ks:
        pol.config.num_steps = k
        pol.config.n_action_steps = chunk_size
        chunks = np.stack([sample_chunk(pol, pre, post, batch, chunk_size, a.device)
                           for _ in range(a.samples)])        # (S, chunk, 7)
        sd = chunks.std(axis=0)                                # (chunk, 7) across samples
        # Second difference along the chunk = jerk proxy; averaged over samples and dims.
        jerk = float(np.abs(np.diff(chunks, n=2, axis=1)).mean())
        rows.append((k, float(sd.mean()), float(sd[:, :3].mean()), float(sd[:, 3:6].mean()),
                     float(sd[:, 6].mean()), jerk))
        print(f"{k:>3} {rows[-1][1]:>18.5f} {rows[-1][2]:>9.5f} {rows[-1][3]:>9.5f} "
              f"{rows[-1][4]:>9.5f} {jerk:>10.5f}")

    env.close()
    sds = [r[1] for r in rows]
    jerks = [r[5] for r in rows]
    print("\n=== verdict ===")
    print(f"  across-sample sd {'RISES' if sds[-1] > sds[0] else 'falls'} with K "
          f"({sds[0]:.5f} -> {sds[-1]:.5f}, x{sds[-1] / max(sds[0], 1e-9):.2f})"
          f"   -> H-B {'supported' if sds[-1] > sds[0] else 'not supported'}")
    print(f"  within-chunk jerk {'RISES' if jerks[-1] > jerks[0] else 'falls'} with K "
          f"({jerks[0]:.5f} -> {jerks[-1]:.5f}, x{jerks[-1] / max(jerks[0], 1e-9):.2f})"
          f"   -> H-E {'supported' if jerks[-1] > jerks[0] else 'not supported'}")
    print("\nIf variance is what K buys, K is not an accuracy knob for this policy family.")


if __name__ == "__main__":
    main()
