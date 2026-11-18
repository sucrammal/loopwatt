"""Is there a usable force signal on the SO-100 bus, and can we afford to read it?

Two candidate registers on the STS3215:

  Present_Current (69)  raw 2-byte read, no encoding registered in LeRobot.
  Present_Load    (60)  PWM-duty torque proxy, SIGNED -- LeRobot registers a
                        sign-magnitude encoding for it, so direction decodes too.

On Feetech firmware Present_Load is usually the one that is actually populated, and the
sign is worth having: pushing into the plate and lifting off it are different events.

Method. A register is only useful if loading the joint moves it, so this takes a hands-off
baseline first and compares. The separation between the two phases is the whole answer;
absolute units do not matter and are not claimed here.

NOTE ON TORQUE. The arm is POWERED during this test. SOFollower.configure() wraps its
writes in bus.torque_disabled(), which is a context manager documented as guaranteeing
torque is re-enabled on exit -- so by the time connect() returns, the servos are holding
position. That is the condition we want (an unpowered servo draws no current however hard
you push it), but expect the arm to push back.

Usage (Jetson, py3.12 lerobot env, NOT lw310):
  python robot/check_present_current.py --port /dev/serial/by-id/usb-1a86_..._5970072854-if00
"""
import argparse
import time

import numpy as np
from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower

REGS = ["Present_Load", "Present_Current"]


def sample(robot, names, seconds, hz=30):
    out = {r: [] for r in REGS}
    dt = {r: [] for r in REGS}
    t_end = time.perf_counter() + seconds
    while time.perf_counter() < t_end:
        t0 = time.perf_counter()
        robot.bus.sync_read("Present_Position")
        for r in REGS:
            a = time.perf_counter()
            try:
                v = robot.bus.sync_read(r)
                out[r].append([float(v[n]) for n in names])
            except Exception:
                out[r].append([float("nan")] * len(names))
            dt[r].append((time.perf_counter() - a) * 1e3)
        time.sleep(max(0.0, 1 / hz - (time.perf_counter() - t0)))
    return {r: np.asarray(out[r]) for r in REGS}, {r: np.asarray(dt[r]) for r in REGS}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", required=True)
    p.add_argument("--id", default="my_follower")
    p.add_argument("--seconds", type=float, default=10.0)
    a = p.parse_args()

    robot = SOFollower(SOFollowerRobotConfig(port=a.port, id=a.id, cameras={}))
    robot.connect(calibrate=False)
    names = list(robot.bus.motors)
    print(f"connected: {len(names)} motors. The arm is POWERED and holding position.\n")

    input(f"PHASE 1/2 -- hands OFF the arm. Press enter to record {a.seconds:.0f} s of baseline. ")
    base, _ = sample(robot, names, a.seconds)
    print("  done.\n")

    print("PHASE 2/2 -- load it HARD for the next %.0f s:" % a.seconds)
    print("   * push each joint against its hold, especially shoulder_lift and wrist_flex")
    print("   * CLAMP THE GRIPPER on something solid -- the gripper is the one that matters")
    print("     for detecting insertion, and it read a flat zero last time.")
    input("  Press enter to start. ")
    load, dt = sample(robot, names, a.seconds)
    robot.disconnect()
    print("  done.\n")

    for reg in REGS:
        b, l = base[reg], load[reg]
        print(f"=== {reg} ===")
        print(f"  {'motor':16} {'idle max':>9} {'loaded max':>11} {'loaded std':>11} {'distinct':>9}  verdict")
        live = 0
        for i, n in enumerate(names):
            bi, li = b[:, i], l[:, i]
            nd = len(np.unique(li[~np.isnan(li)]))
            moved = np.nanmax(np.abs(li)) > max(3 * (np.nanmax(np.abs(bi)) or 1), 20) and nd >= 8
            live += moved
            print(f"  {n:16} {np.nanmax(np.abs(bi)):9.0f} {np.nanmax(np.abs(li)):11.0f} "
                  f"{np.nanstd(li):11.1f} {nd:9d}  {'USABLE' if moved else 'flat'}")
        print(f"  -> {live}/{len(names)} joints carry a usable signal on {reg}\n")

    print("=== budget, p99 per read (33.3 ms loop) ===")
    for reg in REGS:
        print(f"  {reg:16} {np.percentile(dt[reg], 99):5.2f} ms")


if __name__ == "__main__":
    main()
