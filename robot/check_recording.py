"""Is episode 0 of a fresh session actually usable? Structure and timing, before you record 150.

robot/inspect_episodes.py covers the visual half -- contact sheets, exposure drift, a
front/wrist swap. This covers what a picture cannot show:

  * action is still 6-dim. hw_to_dataset_features collapses every non-visual float into
    one vector, so a mistake in observation_features silently widens the ACTION space too,
    and a 12-dim action dataset is unrecoverable.
  * observation.state has the layout we think: six positions, then six loads.
  * the load columns actually move. A register that reads but never changes is worse than
    no column, because it trains the policy to ignore an input that looks informative.
Cadence is deliberately NOT checked here, because it cannot be. dataset_writer.py sets
timestamp = frame_index / fps, so the recorded intervals are exactly 1/fps whatever the
loop actually did, and a check against them passes unconditionally. The recorder logs no
overrun warning either. Measure the rate live instead, before recording:
robot/check_loop_rate.py.

  ~/lerobot/.venv/bin/python robot/check_recording.py loopwatt/loopwatt_slot_v3
"""

import argparse

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

FPS = 30
N_MOTORS = 6


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("repo_id")
    p.add_argument("--root", default=None, help="defaults to the HF cache")
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--expect-load", action="store_true",
                   help="require the six load dims (a v3 dataset); off, they are only reported")
    a = p.parse_args()

    ds = LeRobotDataset(a.repo_id, root=a.root, episodes=[a.episode])
    feats = ds.meta.features
    ok = True

    print(f"=== {a.repo_id}, episode {a.episode}: {len(ds)} frames "
          f"({len(ds)/FPS:.1f} s at {FPS} Hz) ===\n")

    print("=== 1. shapes ===")
    act = feats["action"]["shape"][0]
    st = feats["observation.state"]["shape"][0]
    print(f"  action           {act:3d}   {'OK' if act == N_MOTORS else 'WRONG -- must be 6'}")
    print(f"  observation.state{st:3d}")
    if act != N_MOTORS:
        ok = False
        print("  -> the action space was widened. Do not keep this dataset.")
    names = feats["observation.state"].get("names") or []
    print(f"  state names      {list(names)}")
    has_load = st == 2 * N_MOTORS
    if a.expect_load and not has_load:
        ok = False
        print("  -> expected 12 state dims and got %d: the load follower was not used." % st)

    print("\n=== 2. do the load columns carry anything? ===")
    if not has_load:
        print("  no load dims in this dataset (6-dim state); skipping.")
    else:
        s = torch.stack([ds[i]["observation.state"] for i in range(len(ds))]).numpy()
        pos, load = s[:, :N_MOTORS], s[:, N_MOTORS:]
        print(f"  {'dim':18} {'min':>9} {'max':>9} {'std':>9}  verdict")
        dead = []
        for i in range(N_MOTORS):
            nm = names[N_MOTORS + i] if len(names) == 2 * N_MOTORS else f"load[{i}]"
            col = load[:, i]
            live = col.std() > 1e-6 and np.ptp(col) > 0
            if not live:
                dead.append(nm)
            print(f"  {nm:18} {col.min():9.2f} {col.max():9.2f} {col.std():9.2f}  "
                  f"{'moves' if live else 'FLAT'}")
        if dead:
            ok = False
            print(f"  -> flat for the whole episode: {dead}. Stop and re-check the bus.")
        if np.allclose(pos, load):
            ok = False
            print("  -> load is identical to position: the same register was read twice.")

    print("\n=== 3. cadence ===")
    print("  not checkable from the dataset: timestamp = frame_index / fps "
          "(dataset_writer.py), so it reads 33.33 ms whatever the loop did.")
    print("  run robot/check_loop_rate.py before a session instead.")

    print("\n=== 4. cameras present ===")
    for k, f in feats.items():
        if f["dtype"] in ("image", "video"):
            print(f"  {k:34} {tuple(f['shape'])}")

    print("\n" + ("PASS -- record the rest of the session." if ok else
                  "FAIL -- do not record more until the above is fixed."))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
