"""Look at what was actually recorded, before committing an hour to a full session.

The failure this guards against is silent: a camera that reset its exposure, a front/wrist swap, a
block that does not separate from the background. None of it shows up in the recorder's output, and
all of it ruins the dataset. Three episodes and two minutes here is the cheap version of finding
out after training.

Writes a contact sheet per episode (both cameras, four points through the episode) and prints
per-camera brightness against the values the v1 session was locked at.

  ~/lerobot/.venv/bin/python robot/inspect_episodes.py loopwatt/loopwatt_slot_v2
  # then: scp jetson-agx:~/loopwatt/out/inspect/*.png .
"""

import argparse
from pathlib import Path

import numpy as np

# What docs/setup/camera_settings.txt locked the v1 session at. Far from these and the exposure
# has drifted; the overhead camera sat at 245 of 255 once after a reboot.
EXPECTED_LUMA = {"front": 102.0, "wrist": 114.0}


def to_uint8_hwc(frame) -> np.ndarray:
    """LeRobotDataset hands back CHW float in [0,1]; contact sheets want HWC uint8."""
    a = frame.numpy() if hasattr(frame, "numpy") else np.asarray(frame)
    if a.ndim == 3 and a.shape[0] in (1, 3):
        a = np.transpose(a, (1, 2, 0))
    if a.dtype != np.uint8:
        a = (np.clip(a, 0.0, 1.0) * 255).astype(np.uint8)
    return a


def episode_bounds(ds, ep: int) -> tuple[int, int]:
    """First and last-plus-one global frame index of an episode.

    LeRobot has moved this around between versions: older builds expose
    ``ds.episode_data_index["from"|"to"]``, newer ones put ``dataset_from_index`` /
    ``dataset_to_index`` columns on ``ds.meta.episodes``. Try both, then fall back to summing
    lengths, so this keeps working on the board and on the Mac.
    """
    idx = getattr(ds, "episode_data_index", None)
    if idx is not None:
        return int(idx["from"][ep]), int(idx["to"][ep])

    eps = getattr(ds.meta, "episodes", None)
    if eps is not None:
        cols = getattr(eps, "column_names", [])
        if "dataset_from_index" in cols and "dataset_to_index" in cols:
            return int(eps["dataset_from_index"][ep]), int(eps["dataset_to_index"][ep])
        if "length" in cols:
            lengths = list(eps["length"])
            lo = sum(lengths[:ep])
            return lo, lo + lengths[ep]

    raise RuntimeError("cannot locate episode boundaries in this LeRobot version")


def luma(img: np.ndarray) -> float:
    return float(0.299 * img[..., 0].mean() + 0.587 * img[..., 1].mean() + 0.114 * img[..., 2].mean())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("repo_id")
    p.add_argument("--root", default=None, help="defaults to the HF cache")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--out", default="out/inspect")
    args = p.parse_args()

    from PIL import Image

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(args.repo_id, root=args.root)
    meta = ds.meta
    cam_keys = [k for k in ds.features if "image" in k]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"{args.repo_id}: {meta.total_episodes} episodes, {meta.total_frames} frames @ {meta.fps} fps")
    print(f"cameras: {cam_keys}\n")

    n_show = min(args.episodes, meta.total_episodes)
    for ep in range(n_show):
        lo, hi = episode_bounds(ds, ep)
        n = hi - lo
        picks = [lo, lo + n // 3, lo + 2 * n // 3, hi - 1]

        tiles, stats = [], {}
        for key in cam_keys:
            name = key.split(".")[-1]
            row = [to_uint8_hwc(ds[i][key]) for i in picks]
            stats[name] = float(np.mean([luma(t) for t in row]))
            tiles.append(np.concatenate(row, axis=1))
        sheet = np.concatenate(tiles, axis=0)

        path = out / f"ep{ep:03d}.png"
        Image.fromarray(sheet).save(path)

        dur = n / meta.fps
        note = []
        for name, v in stats.items():
            want = EXPECTED_LUMA.get(name)
            flag = ""
            if want is not None and abs(v - want) > 35:
                flag = f"  <-- off from the locked {want:.0f}, check camsettings.sh"
            note.append(f"{name} luma {v:5.1f}{flag}")
        print(f"ep{ep:03d}  {n:4d} frames ({dur:4.1f}s)  " + "   ".join(note))
        print(f"        {path}")

    print(
        "\nRows are cameras in the order above, columns are start -> end. Check that the top row is "
        "the OVERHEAD view: front and wrist swapped is silent and ruins every trial."
    )


if __name__ == "__main__":
    main()
