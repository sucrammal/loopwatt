"""Closed-loop LIBERO rollouts with K and T_a exposed as knobs.

This is the quality half of the two-stage join (see docs/libero_plan.md). It replaces the
teacher-forced offline proxies e_gt / e_joint, which were flat in K, with online success.

  K    = policy.config.num_steps       flow-matching integration steps (analog of DDIM steps)
  T_a  = policy.config.n_action_steps  actions executed per inference (chunk_size caps it at 50)

Both are inference-time settings, so one checkpoint covers the whole grid.

Per episode it writes one row; per inference it accumulates latency, so the same run yields the
L(K) curve on whatever device it ran on. Power is NOT measured here -- it comes from the Jetson
grid in results/chunk_bench.csv. Parallel rollouts cannot measure power at all, because batching
changes per-inference energy.

  LIBERO_CONFIG_PATH=.libero .venv/bin/python libero_rollout.py --k 10 --ta 10 --episodes 5
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from robosuite.utils.transform_utils import quat2axisangle

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

REPO = "HuggingFaceVLA/smolvla_libero"
RES = 256          # the checkpoint's input size; images are padded to 512 internally either way
SETTLE_STEPS = 10  # objects are dropped into place on reset and must come to rest first

FIELDS = ["run_id", "device", "suite", "task_id", "episode", "init_state", "k", "ta",
          "transform", "swap_cameras", "action_repeat",
          "success", "steps", "n_infer", "lat_med_ms", "lat_p99_ms", "wall_s", "task"]


TRANSFORMS = {
    "none": lambda a: a,
    "vflip": lambda a: a[::-1],          # MuJoCo renders bottom-up; this is the geometric fix
    "rot180": lambda a: a[::-1, ::-1],   # what OpenVLA's LIBERO eval applies
}


def build_obs(obs, task_text, transform="vflip", swap_cameras=False):
    """LIBERO observation -> the checkpoint's input contract.

    State is [eef_pos(3), eef_axis_angle(3), gripper_qpos(2)], confirmed against the shipped
    normalizer stats (dim 3 mean 2.972 ~ pi, the gripper-down rotation; dims 6-7 symmetric
    +/-0.027). Images are flipped because MuJoCo renders bottom-up -- feeding them unflipped
    costs success rate silently, with no error anywhere.
    """
    state = np.concatenate([obs["robot0_eef_pos"],
                            quat2axisangle(obs["robot0_eef_quat"]),
                            obs["robot0_gripper_qpos"]]).astype(np.float32)

    tf = TRANSFORMS[transform]

    def img(key):
        a = tf(obs[key]).copy()
        return torch.from_numpy(a).permute(2, 0, 1).float() / 255.0

    cam1, cam2 = "agentview_image", "robot0_eye_in_hand_image"
    if swap_cameras:
        cam1, cam2 = cam2, cam1
    return {
        "observation.images.image": img(cam1),
        "observation.images.image2": img(cam2),
        "observation.state": torch.from_numpy(state),
        "task": task_text,
    }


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


def run_episode(env, policy, pre, post, init_state, task_text, max_steps, device,
                transform="vflip", swap_cameras=False, action_repeat=1):
    policy.reset()
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(SETTLE_STEPS):
        obs, _, _, _ = env.step(np.zeros(7))

    lat, success, steps = [], False, 0
    for steps in range(1, max_steps + 1):
        batch = build_obs(obs, task_text, transform, swap_cameras)
        fresh = policy.count_queued_actions() == 0   # this call will run the model
        t0 = time.perf_counter()
        with torch.inference_mode():
            action = post(policy.select_action(pre(batch)))
        if device == "mps":
            torch.mps.synchronize()                  # MPS is async; without this we time nothing
        if fresh:
            lat.append((time.perf_counter() - t0) * 1000.0)
        a_np = action.squeeze(0).cpu().numpy()
        # action_repeat > 1 applies one policy action over several env steps, for when the policy
        # was trained at a lower rate than the simulator runs at.
        for _ in range(action_repeat):
            obs, _, done, _ = env.step(a_np)
            if done:
                break
        if done:
            success = True
            break
    return success, steps, lat


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--task-id", type=int, default=0)
    p.add_argument("--k", type=int, default=10, help="num_steps: flow-matching integration steps")
    p.add_argument("--ta", type=int, default=10, help="n_action_steps: actions per inference")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--device", default="mps")
    p.add_argument("--transform", default="vflip", choices=list(TRANSFORMS),
                   help="image orientation fix applied before the policy sees the frame")
    p.add_argument("--swap-cameras", action="store_true",
                   help="feed the wrist camera as observation.images.image instead of agentview")
    p.add_argument("--action-repeat", type=int, default=1,
                   help="env steps per policy action; the training set is 10 fps while robosuite "
                        "runs at 20, so 2 may be the matching rate")
    p.add_argument("--out", default="results/libero_rollouts.csv")
    a = p.parse_args()

    suite = benchmark.get_benchmark_dict()[a.suite]()
    task = suite.get_task(a.task_id)
    bddl = str(Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file)
    init_states = suite.get_task_init_states(a.task_id)

    print(f"{a.suite}[{a.task_id}]  {task.language}")
    print(f"K={a.k}  T_a={a.ta}  device={a.device}  transform={a.transform}  "
          f"swap={a.swap_cameras}  repeat={a.action_repeat}  "
          f"episodes={a.episodes}/{len(init_states)} inits")

    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=RES, camera_widths=RES)
    env.seed(0)
    policy, pre, post = load_policy(a.k, a.ta, a.device)

    run_id = time.strftime("%Y%m%d_%H%M%S")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    f = out.open("a", newline="")
    w = csv.DictWriter(f, FIELDS)
    if new:
        w.writeheader()

    n_ok = 0
    for ep in range(a.episodes):
        t0 = time.time()
        ok, steps, lat = run_episode(env, policy, pre, post, init_states[ep % len(init_states)],
                                     task.language, a.max_steps, a.device,
                                     a.transform, a.swap_cameras, a.action_repeat)
        n_ok += ok
        w.writerow(dict(run_id=run_id, device=a.device, suite=a.suite, task_id=a.task_id,
                        episode=ep, init_state=ep % len(init_states), k=a.k, ta=a.ta,
                        transform=a.transform, swap_cameras=int(a.swap_cameras),
                        action_repeat=a.action_repeat,
                        success=int(ok), steps=steps, n_infer=len(lat),
                        lat_med_ms=round(float(np.median(lat)), 2) if lat else "",
                        lat_p99_ms=round(float(np.percentile(lat, 99)), 2) if lat else "",
                        wall_s=round(time.time() - t0, 1), task=task.language))
        f.flush()
        print(f"  ep {ep:<3} {'OK ' if ok else 'fail'} steps={steps:<4} "
              f"infer={len(lat):<4} L_med={np.median(lat):6.1f} ms  {time.time() - t0:5.1f}s")

    f.close()
    env.close()
    print(f"\nsuccess {n_ok}/{a.episodes}   wrote {out}")


if __name__ == "__main__":
    main()
