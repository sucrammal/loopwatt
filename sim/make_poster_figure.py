"""Render LIBERO scenes at print resolution, straight from the simulator.

The rollout's frames come from the policy's observation, which is fixed at 256 px -- fine for
checking what the policy saw, far too soft for a 36x48 in poster or a printed paper. This
drives OffScreenRenderEnv directly with large cameras purely to make a figure. It runs no
policy, so it is an illustration of the scene, not a record of a run, and the caption must say
so.

--settle is what separates the two jobs this script does. At 0 the frame IS the task's initial
state, which is what a "tasks used" figure should show. Above 0 the arm is driven down for N
steps with a fixed open-loop action so it looks like it is doing something, which is what the
poster's hero image wanted. A figure caption that says "initial state" must come from
--settle 0.

Paper's Fig. 5 (run from the repo root, needs sim/.venv for LIBERO):
  sim/.venv/bin/python sim/make_poster_figure.py --settle 0 --size 512 \
      --cameras agentview --out ../LoopWatt-documentation/final-paper/figs \
      --tasks libero_spatial:0=task_spatial0 libero_10:8=task_long8 \
              libero_object:0=task_object0 libero_goal:5=task_goal5 \
              libero_10:3=task_long3
"""
import argparse, os, pathlib

os.environ.setdefault("MUJOCO_GL", "cgl")


def parse_spec(spec):
    """`suite:id` or `suite:id=stem`. The stem is the output filename without extension."""
    body, _, stem = spec.partition("=")
    suite, _, tid = body.partition(":")
    if not suite or not tid.isdigit():
        raise argparse.ArgumentTypeError(f"expected suite:id[=stem], got {spec!r}")
    return suite, int(tid), stem or f"{suite}_{tid}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tasks", nargs="+", type=parse_spec, default=[parse_spec("libero_spatial:0")])
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("/tmp/lw_hi"))
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--settle", type=int, default=40,
                    help="open-loop steps before capture; 0 captures the initial state")
    ap.add_argument("--cameras", nargs="+", default=["agentview", "robot0_eye_in_hand"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    import numpy as np, imageio.v3 as iio
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    for suite, tid, stem in args.tasks:
        task = benchmark.get_benchmark_dict()[suite]().get_task(tid)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        print(f"{suite}[{tid}]: {task.language}")
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=args.size,
                                 camera_widths=args.size, camera_names=args.cameras)
        env.seed(args.seed)
        obs = env.reset()
        for _ in range(args.settle):     # reach down a little so the arm is doing something
            obs, *_ = env.step(np.array([0.0, 0.0, -0.35, 0, 0, 0, -1.0]))
        for cam in args.cameras:
            img = obs[f"{cam}_image"][::-1]            # LIBERO returns these flipped
            name = stem if len(args.cameras) == 1 else f"{stem}_{cam}"
            iio.imwrite(args.out / f"{name}.png", img)
            print(f"  wrote {name}.png {img.shape}")
        env.close()


if __name__ == "__main__":
    main()
