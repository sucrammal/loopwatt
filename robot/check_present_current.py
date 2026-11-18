"""Does the SO-100's STS3215 actually report Present_Current, and can we afford to read it?

Two separate questions, and both have to be yes before current is worth recording.

1. SIGNAL. "Present_Current" is in the STS/SMS control table at address 69, so the read
   succeeds whatever the firmware does. Plenty of cheap Feetech servos leave it at zero or
   report a quantised PWM proxy. The only way to know is to load the arm and watch.

2. BUDGET. Recording runs at 30 Hz, so the control loop has 33.3 ms. Position already costs
   one sync_read; current is a second one. If the pair does not fit, the dataset's timing is
   corrupted -- which is strictly worse than having no current at all.

Usage (on the Jetson, in the py3.12 lerobot env, NOT lw310):
  python robot/check_present_current.py --port /dev/serial/by-id/usb-1a86_..._5970072854-if00

Grab the arm and resist it while this runs. Torque is left off, so it is safe to move by hand.
"""
import argparse
import time

import numpy as np
from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", required=True)
    p.add_argument("--id", default="my_follower")
    p.add_argument("--seconds", type=float, default=12.0)
    a = p.parse_args()

    robot = SOFollower(SOFollowerRobotConfig(port=a.port, id=a.id, cameras={}))
    robot.connect(calibrate=False)
    names = list(robot.bus.motors)
    print(f"connected: {len(names)} motors\n")
    print("Move and resist the arm by hand for the next %.0f s.\n" % a.seconds)

    cur, t_pos, t_cur = [], [], []
    t_end = time.perf_counter() + a.seconds
    while time.perf_counter() < t_end:
        t0 = time.perf_counter()
        robot.bus.sync_read("Present_Position")
        t1 = time.perf_counter()
        c = robot.bus.sync_read("Present_Current")
        t2 = time.perf_counter()
        cur.append([c[n] for n in names])
        t_pos.append((t1 - t0) * 1e3)
        t_cur.append((t2 - t1) * 1e3)
        time.sleep(max(0.0, 1 / 30 - (time.perf_counter() - t0)))

    robot.disconnect()
    cur = np.asarray(cur, dtype=float)

    print("=== 1. SIGNAL: is there anything in the register? ===")
    print(f"  {'motor':16} {'min':>8} {'max':>8} {'mean':>8} {'std':>8} {'distinct':>9}")
    for i, n in enumerate(names):
        col = cur[:, i]
        print(f"  {n:16} {col.min():8.0f} {col.max():8.0f} {col.mean():8.1f} "
              f"{col.std():8.1f} {len(np.unique(col)):9d}")
    alive = [n for i, n in enumerate(names) if cur[:, i].std() > 0]
    print(f"\n  motors whose value moved at all: {len(alive)}/{len(names)}  {alive}")
    if not alive:
        print("  -> VERDICT: the register is dead on this firmware. Do not record it.")
    elif len(alive) < len(names):
        print("  -> VERDICT: partial. Usable, but check which joints matter for insertion.")
    else:
        print("  -> VERDICT: live on every joint. Worth recording.")

    print("\n=== 2. BUDGET: does a second sync_read fit in 33.3 ms? ===")
    pos, c = np.asarray(t_pos), np.asarray(t_cur)
    print(f"  Present_Position  median {np.median(pos):5.2f} ms   p99 {np.percentile(pos,99):5.2f} ms")
    print(f"  Present_Current   median {np.median(c):5.2f} ms   p99 {np.percentile(c,99):5.2f} ms")
    both99 = np.percentile(pos + c, 99)
    print(f"  both, p99         {both99:5.2f} ms   of a 33.3 ms budget "
          f"({100*both99/33.3:.0f}%)")
    print("  -> " + ("fits, with room for the cameras." if both99 < 10
                     else "TIGHT. Cameras need the rest of the budget -- measure a real "
                          "recording session before trusting it."))


if __name__ == "__main__":
    main()
