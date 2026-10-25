"""Mirror training checkpoints to the Hub as they appear, so a reclaimed pod is not a lost night.

`lerobot-train` only pushes a loadable model after the training loop finishes
(`lerobot_train.py:1120`, and the EMA sibling at `:1136`). Until then everything lives on the pod's
local disk. This watches the checkpoints directory and uploads each new step as it lands.

Uploads go to `checkpoints/<step>/` *inside* the target repo rather than to the repo root. That is
deliberate: a backup must not be able to collide with the final push, which writes the root. The
cost is that a backup is not directly loadable by `repo_id`; download the subfolder and point
`--policy.path` at it. See docs/training_plan_v2.md.

  python train/upload_checkpoints.py \
      --output-dir outputs/train/slot_v2_diffusion_h64 \
      --repo-id loopwatt/slot_v2_diffusion_h64

Runs until --stop-file appears, so the launcher can shut it down after a last sweep.
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

LOG = logging.getLogger("ckpt-upload")

# The live weights are a fallback; pretrained_model_ema is what a diffusion policy should be
# evaluated on. training_state is the big one (optimizer moments) and is only needed to *resume*,
# which you cannot do on a different pod anyway without the dataset cache, so it is skipped by
# default to keep uploads quick.
DEFAULT_INCLUDE = ["pretrained_model/**", "pretrained_model_ema/**"]


def step_dirs(ckpt_root: Path) -> list[Path]:
    """Numeric checkpoint directories, oldest first. `last` is a symlink and is skipped."""
    if not ckpt_root.is_dir():
        return []
    out = [d for d in ckpt_root.iterdir() if d.is_dir() and not d.is_symlink() and d.name.isdigit()]
    return sorted(out, key=lambda d: int(d.name))


def is_complete(step_dir: Path) -> bool:
    """Whether a checkpoint has finished being written.

    Uploading a half-written checkpoint wastes bandwidth and produces a backup that cannot be
    loaded, which is worse than no backup because it looks like one. Two cheap guards: the
    weights file exists, and nothing under the directory has been modified in the last 30 s.
    """
    weights = list(step_dir.glob("pretrained_model/model.safetensors"))
    if not weights:
        return False
    newest = max((f.stat().st_mtime for f in step_dir.rglob("*") if f.is_file()), default=0.0)
    return (time.time() - newest) > 30.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", required=True, help="the run's --output_dir")
    p.add_argument("--repo-id", required=True, help="Hub repo to back up into")
    p.add_argument("--interval", type=float, default=120.0, help="seconds between scans")
    p.add_argument("--stop-file", default=None, help="exit once this path exists")
    p.add_argument("--include-training-state", action="store_true", help="also upload optimizer state")
    p.add_argument("--private", action="store_true", default=True)
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    ckpt_root = Path(args.output_dir) / "checkpoints"
    stop_file = Path(args.stop_file) if args.stop_file else None
    allow = list(DEFAULT_INCLUDE) + (["training_state/**"] if args.include_training_state else [])

    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError

    # No token argument: the pod has already run `hf auth login`, and taking it from the ambient
    # login keeps it out of this process's argv.
    api = HfApi()
    try:
        api.create_repo(args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    except HfHubHTTPError as e:
        sys.exit(f"cannot reach {args.repo_id}: {e}")

    LOG.info("watching %s -> %s/checkpoints/", ckpt_root, args.repo_id)
    done: set[str] = set()

    while True:
        stopping = stop_file is not None and stop_file.exists()

        for d in step_dirs(ckpt_root):
            if d.name in done:
                continue
            # When stopping, take the final checkpoint even if its mtime is still warm: training
            # has exited, so nothing is going to write to it any more.
            if not stopping and not is_complete(d):
                continue
            try:
                LOG.info("uploading checkpoint %s", d.name)
                api.upload_folder(
                    folder_path=str(d),
                    path_in_repo=f"checkpoints/{d.name}",
                    repo_id=args.repo_id,
                    repo_type="model",
                    allow_patterns=allow,
                    commit_message=f"Checkpoint backup at step {int(d.name)}",
                )
                done.add(d.name)
                LOG.info("checkpoint %s up", d.name)
            except Exception as e:  # noqa: BLE001 - a failed backup must never kill training
                LOG.warning("checkpoint %s failed, will retry: %s", d.name, e)

        if stopping:
            LOG.info("stop file present; final sweep done, exiting")
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    # Fail loudly rather than silently backing up nothing.
    if os.environ.get("HF_HUB_OFFLINE"):
        sys.exit("HF_HUB_OFFLINE is set; the uploader would do nothing")
    main()
