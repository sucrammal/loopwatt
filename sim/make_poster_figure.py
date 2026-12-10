"""Render the LIBERO scene at print resolution, straight from the simulator.

The rollout's frames come from the policy's observation, which is fixed at 256 px -- fine for
checking what the policy saw, far too soft for a 36x48 in poster. This drives
OffScreenRenderEnv directly with large cameras purely to make a figure. It runs no policy, so
it is an illustration of the scene, not a record of a run, and the caption must say so.
"""
import os, numpy as np, imageio.v3 as iio
os.environ.setdefault("MUJOCO_GL", "cgl")
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

task = benchmark.get_benchmark_dict()["libero_spatial"]().get_task(0)
bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
print("task:", task.language)
env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=1024, camera_widths=1024,
                         camera_names=["agentview", "robot0_eye_in_hand"])
env.seed(0); obs = env.reset()
for _ in range(40):                      # settle, then reach down a little so the arm is doing something
    obs, *_ = env.step(np.array([0.0, 0.0, -0.35, 0, 0, 0, -1.0]))
for k, name in (("agentview_image", "agent"), ("robot0_eye_in_hand_image", "wrist")):
    img = obs[k][::-1]                   # LIBERO returns these flipped
    iio.imwrite(f"/tmp/lw_hi/hires_{name}.png", img)
    print(f"  wrote hires_{name}.png {img.shape}")
env.close()
