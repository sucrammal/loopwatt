r"""Closed-loop LIBERO rollouts with K and T_a exposed as knobs.

This is the quality half of the two-stage join (docs/libero_plan.md). It replaces the
teacher-forced offline proxies e_gt / e_joint, which were flat in K, with online success.

  K    = policy.config.num_steps       flow-matching integration steps (analog of DDIM steps)
  T_a  = policy.config.n_action_steps  actions executed per inference (chunk_size caps it at 50)

Both are inference-time settings, so one checkpoint covers the whole grid.

ENVIRONMENT: this wraps lerobot's own `LiberoEnv` rather than driving OffScreenRenderEnv directly.
That is deliberate and was learned the hard way. A hand-rolled observation path diverged from the
reference in four places at once -- a vertical flip where LIBERO needs a 180-degree rotation, a
zeros(7) settle action where the reference opens the gripper with [0,...,0,-1], no explicit
`use_delta`, and the wrong episode cap -- and the only symptom was a success rate of 20% against a
reference of 100% on the same task. None of them raised an error. Preprocessing that a reference
implementation already owns should not be reimplemented.

Per episode it writes one row; per inference it accumulates latency, so the same run yields the
L(K) curve on whatever device it ran on. Power is NOT measured here -- it comes from the Jetson
grid in results/chunk_bench.csv. Parallel rollouts cannot measure power at all, because batching
changes per-inference energy.

  LIBERO_CONFIG_PATH=.libero .venv/bin/python libero_rollout.py --k 1 --ta 10 --episodes 10
"""

import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch

from lerobot.sim.integrations.libero import (
    LiberoEnv,
    TASK_SUITE_MAX_STEPS,
    _get_suite,
    canonical_observation,
)
from servo_power import ActuatorEnergy, DEFAULT_SPEC, joint_indexes, read_tau_qvel

REPO = "HuggingFaceVLA/smolvla_libero"
RES = 256   # the checkpoint's declared input size

FIELDS = ["run_id", "device", "suite", "task_id", "episode", "init_state", "seed", "k", "ta",
          "success", "steps", "n_infer", "stall_steps", "lat_med_ms", "lat_p99_ms",
          "e_mech_j", "e_brake_j", "s_tau2", "t_active_s", "e_actuator_j", "servo_spec",
          "wall_s", "task"]


def check_out_header(out: Path, fields: list[str]) -> None:
    """Refuse to append rows whose columns do not match the file already on disk.

    Same guard as bench/chunk_bench.py. A schema change that silently appends mismatched rows is
    worse than a crash: the file still parses and every later analysis is quietly wrong.
    """
    if not out.exists() or out.stat().st_size == 0:
        return
    with out.open() as f:
        have = (f.readline().strip() or "").split(",")
    if have != fields:
        raise SystemExit(
            f"{out} has columns {have}\nbut this run writes {fields}\n"
            f"Write to a new --out, or move the old file aside.")


def seed_everything(seed: int) -> None:
    """Seed every source of randomness in a rollout.

    This matters more than it looks. The policy is stochastic -- flow matching draws fresh noise
    per chunk -- so the same (init_state, K) can succeed in one run and fail in the next. Pairing
    on init state removes scene variance but NOT sampling variance, so an unseeded single episode
    per cell is a coin flip rather than a measurement, and a McNemar test over such cells reads
    noise as a K effect.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_policy(k, ta, device):
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    policy = SmolVLAPolicy.from_pretrained(REPO)
    policy.config.num_steps = k
    policy.config.n_action_steps = ta
    policy.to(device).eval()
    # The shipped preprocessor pins device="cuda"; without the override every batch lands on a
    # device the policy is not on.
    pre, post = make_pre_post_processors(
        policy.config, pretrained_path=REPO,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    return policy, pre, post


def to_batch(obs, task_text):
    """LiberoEnv returns {"pixels": {...}, "robot_state": {...}}; canonical_observation is the
    reference mapping to LeRobot keys -- it rotates images 180 degrees and builds the 8-D state.
    Calling it rather than reimplementing it is the whole point of wrapping LiberoEnv."""
    canon = canonical_observation(obs)
    out = {"task": task_text}
    for k, v in canon.items():
        if k.startswith("observation.image"):
            out[k] = torch.from_numpy(np.ascontiguousarray(v)).permute(2, 0, 1).float() / 255.0
        elif k == "observation.state":
            out[k] = torch.from_numpy(np.asarray(v, dtype=np.float32))
    if not any(k.startswith("observation.") for k in out):
        raise SystemExit(f"no observation keys after canonicalisation; got {sorted(canon)}")
    return out


def frame_of(obs):
    """What the policy sees, upright: both cameras side by side, rotated 180 like LIBERO needs.

    Taken from the observation already in hand rather than from env.render(), so the video shows
    the exact pixels the policy was given instead of a second, separately-rendered view. If the
    frames look wrong here, the policy got wrong frames.
    """
    pics = obs.get("pixels", {})
    tiles = [np.ascontiguousarray(pics[k][::-1, ::-1]) for k in sorted(pics)]
    return np.concatenate(tiles, axis=1) if tiles else None


def run_episode(env, policy, pre, post, task_text, max_steps, device, dt, stall_hold,
                frames=None, seed=None):
    policy.reset()
    if seed is not None:
        seed_everything(seed)
    obs, _ = env.reset(seed=seed)
    inner = env._env.env                      # the raw robosuite env, for torques
    idx = joint_indexes(env._env)
    acc = ActuatorEnergy(dt)

    lat, success, steps, stalls = [], False, 0, 0
    last_gripper = -1.0
    for steps in range(1, max_steps + 1):
        fresh = policy.count_queued_actions() == 0
        t0 = time.perf_counter()
        with torch.inference_mode():
            action = post(policy.select_action(pre(to_batch(obs, task_text))))
        if device == "mps":
            torch.mps.synchronize()           # MPS is async; without this we time nothing
        elif device == "cuda":
            torch.cuda.synchronize()
        if fresh:
            lat.append((time.perf_counter() - t0) * 1000.0)

        a = action.squeeze(0).cpu().numpy()
        last_gripper = float(a[-1])
        obs, _, terminated, _, info = env.step(a)
        tau, qvel = read_tau_qvel(env._env, idx)
        acc.add(tau, qvel, phase="", stalled=False)
        if frames is not None:
            frames.append(frame_of(obs))

        if terminated:
            success = bool(info.get("is_success", False))
            break

        # Deadline stall: the async splice engine computes chunk n+1 while executing chunk n. If
        # inference is slower than the chunk, the arm holds its last pose and burns actuator
        # energy for no progress. stall_hold is how many steps that is, from the measured L.
        if fresh and stall_hold:
            hold = np.array([0, 0, 0, 0, 0, 0, last_gripper], dtype=np.float32)
            for _ in range(stall_hold):
                obs, _, terminated, _, info = env.step(hold)
                tau, qvel = read_tau_qvel(env._env, idx)
                acc.add(tau, qvel, phase="", stalled=True)
                stalls += 1
                if frames is not None:
                    frames.append(frame_of(obs))
                if terminated:
                    break
            if terminated:
                success = bool(info.get("is_success", False))
                break
    return success, steps, lat, stalls, acc, len(idx)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--task-id", type=int, default=0)
    p.add_argument("--k", type=int, default=1, help="num_steps: flow-matching integration steps")
    p.add_argument("--ta", type=int, default=10, help="n_action_steps: actions per inference")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=None,
                   help="default is the suite's cap from lerobot (spatial 280)")
    p.add_argument("--device", default="mps")
    p.add_argument("--seed", type=int, default=None,
                   help="base seed; episode n uses seed+n. Without it the policy's sampling noise "
                        "is unseeded and a cell is not reproducible -- see seed_everything().")
    p.add_argument("--stall-hold", type=int, default=0,
                   help="control steps the arm holds after each inference, standing in for a "
                        "missed deadline. 0 = synchronous, which is what published evals do.")
    p.add_argument("--video-dir", default=None,
                   help="write an mp4 per recorded episode here; shows exactly the frames the "
                        "policy was given, both cameras side by side")
    p.add_argument("--video-episodes", type=int, default=1,
                   help="how many of the episodes to record (rendering costs time)")
    p.add_argument("--out", default="results/libero_rollouts.csv")
    a = p.parse_args()

    suite = _get_suite(a.suite)
    task = suite.get_task(a.task_id)
    max_steps = a.max_steps or TASK_SUITE_MAX_STEPS.get(a.suite, 300)
    dt = 1.0 / 20.0

    print(f"{a.suite}[{a.task_id}]  {task.language}")
    print(f"K={a.k}  T_a={a.ta}  device={a.device}  stall_hold={a.stall_hold}  "
          f"max_steps={max_steps}  episodes={a.episodes}")

    policy, pre, post = load_policy(a.k, a.ta, a.device)
    run_id = time.strftime("%Y%m%d_%H%M%S")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    check_out_header(out, FIELDS)
    new = not out.exists()
    f = out.open("a", newline="")
    w = csv.DictWriter(f, FIELDS)
    if new:
        w.writeheader()

    n_ok = 0
    for ep in range(a.episodes):
        # episode_index selects which init state the env starts from, so the same ep index is the
        # same initial condition at every K. That makes the K comparison paired.
        # obs_type must be pixels_agent_pos: the default "pixels" drops robot_state entirely,
        # and the policy needs the 8-D observation.state built from it.
        env = LiberoEnv(task_suite=suite, task_id=a.task_id, task_suite_name=a.suite,
                        obs_type="pixels_agent_pos",
                        observation_width=RES, observation_height=RES,
                        episode_index=ep, episode_length=max_steps)
        t0 = time.time()
        frames = [] if (a.video_dir and ep < a.video_episodes) else None
        ep_seed = None if a.seed is None else a.seed + ep
        ok, steps, lat, stalls, acc, n_j = run_episode(
            env, policy, pre, post, task.language, max_steps, a.device, dt, a.stall_hold,
            frames=frames, seed=ep_seed)
        n_ok += ok
        row = dict(run_id=run_id, device=a.device, suite=a.suite, task_id=a.task_id,
                   episode=ep, init_state=ep, seed="" if ep_seed is None else ep_seed,
                   k=a.k, ta=a.ta, success=int(ok), steps=steps,
                   n_infer=len(lat), stall_steps=stalls,
                   lat_med_ms=round(float(np.median(lat)), 2) if lat else "",
                   lat_p99_ms=round(float(np.percentile(lat, 99)), 2) if lat else "",
                   wall_s=round(time.time() - t0, 1), task=task.language)
        row.update({k: v for k, v in acc.as_row(spec=DEFAULT_SPEC, n_joints=n_j).items()
                    if k in FIELDS})
        w.writerow(row)
        f.flush()
        if frames:
            import imageio.v3 as iio
            vd = Path(a.video_dir)
            vd.mkdir(parents=True, exist_ok=True)
            name = f"{a.suite}_t{a.task_id}_k{a.k}_ta{a.ta}_ep{ep}_{'ok' if ok else 'fail'}.mp4"
            iio.imwrite(vd / name, np.stack(frames), fps=20, codec="libx264")
            print(f"       video -> {vd / name}  ({len(frames)} frames)")
        env.close()
        print(f"  ep {ep:<3} {'OK ' if ok else 'fail'} steps={steps:<4} infer={len(lat):<4} "
              f"stall={stalls:<4} L_med={np.median(lat):6.1f} ms  "
              f"E_act={row['e_actuator_j']:7.1f} J  {time.time() - t0:5.1f}s")

    f.close()
    print(f"\nsuccess {n_ok}/{a.episodes}   wrote {out}")


if __name__ == "__main__":
    main()
