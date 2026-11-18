"""Can the recording loop hold 30 Hz with both cameras and the load read? Measure it.

This has to be a live pre-flight, not a check on the recorded data. LeRobot writes
timestamp = frame_index / fps (dataset_writer.py), so a dataset recorded at 22 Hz carries
timestamps claiming 30 Hz and nothing downstream can tell. The recorder logs no overrun
warning either. The only honest way to know is to run the real observation path and time it.

What it does: builds the same follower and the same two cameras the recorder would, then
calls get_observation() in a 30 Hz loop and reports the achieved rate and where the time
went. Teleop is not involved, so the arm holds position and nothing moves.

  ~/lerobot/.venv/bin/python robot/check_loop_rate.py \
      --port /dev/serial/by-id/usb-1a86_USB_Single_Serial_5970072854-if00
"""

import argparse
import time

import numpy as np
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig

FRONT = "/dev/v4l/by-id/usb-USB_Camera_USB_Camera_20250807114148-video-index0"
WRIST = "/dev/v4l/by-id/usb-Innomaker_Innomaker-U20CAM-1080p-S1_SN0001-video-index0"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", required=True)
    p.add_argument("--id", default="my_follower")
    p.add_argument("--front", default=FRONT)
    p.add_argument("--wrist", default=WRIST)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--seconds", type=float, default=15.0)
    p.add_argument("--no-load", action="store_true", help="plain so100_follower, for comparison")
    a = p.parse_args()

    cams = {
        "front": OpenCVCameraConfig(index_or_path=a.front, width=640, height=480, fps=30, fourcc="MJPG"),
        "wrist": OpenCVCameraConfig(index_or_path=a.wrist, width=640, height=480, fps=30, fourcc="MJPG"),
    }
    if a.no_load:
        from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
        from lerobot.robots.so_follower.so_follower import SO100Follower
        robot = SO100Follower(SOFollowerRobotConfig(port=a.port, id=a.id, cameras=cams))
        label = "so100_follower (position only)"
    else:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from robot.so_follower_load import SO100FollowerLoad, SO100FollowerLoadConfig
        robot = SO100FollowerLoad(SO100FollowerLoadConfig(port=a.port, id=a.id, cameras=cams))
        label = "so100_follower_load (position + Present_Load)"

    robot.connect(calibrate=False)
    budget = 1.0 / a.fps
    print(f"\n{label}, target {a.fps} Hz ({1000*budget:.2f} ms)\n")
    print("warming up ...")
    for _ in range(a.fps):
        robot.get_observation()

    obs_ms, loop_ms = [], []
    t_prev = time.perf_counter()
    t_end = t_prev + a.seconds
    while time.perf_counter() < t_end:
        t0 = time.perf_counter()
        robot.get_observation()
        t1 = time.perf_counter()
        obs_ms.append((t1 - t0) * 1e3)
        time.sleep(max(0.0, budget - (t1 - t0)))
        t2 = time.perf_counter()
        loop_ms.append((t2 - t_prev) * 1e3)
        t_prev = t2
    robot.disconnect()

    obs, loop = np.asarray(obs_ms), np.asarray(loop_ms[1:])
    over = int((obs > 1000 * budget).sum())
    print(f"\n=== get_observation() cost ===")
    print(f"  median {np.median(obs):6.2f} ms   p99 {np.percentile(obs, 99):6.2f} ms   "
          f"max {obs.max():6.2f} ms   of a {1000*budget:.2f} ms budget")
    print(f"  calls over budget: {over} of {len(obs)}  ({100*over/len(obs):.1f}%)")
    print(f"\n=== achieved loop rate ===")
    print(f"  median {1000/np.median(loop):5.2f} Hz   worst {1000/loop.max():5.2f} Hz")
    headroom = 100 * (1 - np.percentile(obs, 99) / (1000 * budget))
    print(f"  headroom at p99: {headroom:.0f}%")
    if over > 0.01 * len(obs):
        print("\n  -> DOES NOT HOLD. Recording at this fps would silently drop frames,")
        print("     and the dataset's timestamps would not show it. Lower fps or drop the load read.")
        raise SystemExit(1)
    print("\n  -> holds. Safe to record at this rate.")


if __name__ == "__main__":
    main()
