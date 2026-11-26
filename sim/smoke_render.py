"""Does LIBERO render offscreen on this Mac? That is the one thing that decides whether
the whole local track is viable, so it gets its own script with no policy in the way.

  LIBERO_CONFIG_PATH=.libero .venv/bin/python smoke_render.py
"""
import os
import time

import numpy as np

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

SUITE = os.environ.get("SUITE", "libero_spatial")
TASK_ID = int(os.environ.get("TASK_ID", 0))
RES = int(os.environ.get("RES", 256))

bd = benchmark.get_benchmark_dict()
print("suites:", sorted(bd))
suite = bd[SUITE]()
print(f"\n{SUITE}: {suite.n_tasks} tasks")
for i in range(suite.n_tasks):
    print(f"  [{i}] {suite.get_task(i).language}")

task = suite.get_task(TASK_ID)
bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
print(f"\ntask {TASK_ID}: {task.language}\n  bddl: {bddl}")

t0 = time.time()
env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=RES, camera_widths=RES)
print(f"  env built in {time.time() - t0:.1f}s  (MUJOCO_GL={os.environ.get('MUJOCO_GL', 'unset')})")

env.seed(0)
obs = env.reset()
init_states = suite.get_task_init_states(TASK_ID)
print(f"  {len(init_states)} init states")
obs = env.set_init_state(init_states[0])

print("\nobservation keys:")
for k, v in sorted(obs.items()):
    print(f"  {k:<34} {getattr(v, 'shape', type(v).__name__)} {getattr(v, 'dtype', '')}")

# Step rate with rendering on, which is what a rollout actually pays.
n = 50
t0 = time.time()
for _ in range(n):
    obs, reward, done, info = env.step(np.zeros(7))
dt = time.time() - t0
print(f"\n{n} steps in {dt:.2f}s = {n / dt:.1f} steps/s  (20 Hz control -> {n / dt / 20:.1f}x realtime)")

img = obs["agentview_image"]
print(f"agentview {img.shape} {img.dtype} min={img.min()} max={img.max()} mean={img.mean():.1f}")
if img.max() == img.min():
    raise SystemExit("FAIL: frame is uniform -- the GL context produced nothing")

os.makedirs("out", exist_ok=True)
try:
    import imageio.v3 as iio
    for name in ("agentview_image", "robot0_eye_in_hand_image"):
        if name in obs:
            # LIBERO renders bottom-up (MuJoCo convention); flip or the policy sees upside-down input.
            iio.imwrite(f"out/{name}.png", obs[name][::-1])
    print("wrote out/*.png -- EYEBALL THESE: upside-down frames silently tank success rate")
except ImportError:
    print("(imageio not installed; skipped PNG dump)")

env.close()
print("\nOK")
