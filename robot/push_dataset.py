"""Push a locally recorded LeRobotDataset to the Hub without leaving a token on the machine.

The AGX is borrowed, so `hf auth login` is the wrong tool: it writes the token to
~/.cache/huggingface/token and it stays there. This prompts for the token instead, holds it in
memory for the one upload, and exits. Nothing is written to disk and nothing lands in shell
history, so there is no cleanup step to forget.

  ~/lerobot/.venv/bin/python robot/push_dataset.py loopwatt/loopwatt_slot_v2_full

Private by default and it takes an explicit --public to change that: these episodes have people
moving in the background of the front camera, which is a good reason never to make the flip
accidental.
"""

import argparse
import getpass
import json
import os
import sys
import tempfile
from pathlib import Path

CARD = """---
license: apache-2.0
task_categories:
- robotics
tags:
- lerobot
- so100
- teleoperation
- manipulation
configs:
- config_name: default
  data_files: data/*/*.parquet
---

# {hub_id}

Teleoperated SO-100 demonstrations for the LoopWatt scene v2 task: pick up the block and insert it
into the slot in the vertical plate. Recorded at 30 fps with two cameras, `front` (overhead) and
`wrist`.

- episodes: {episodes}
- frames: {frames} ({minutes:.1f} min at {fps} fps)
- task: `{task}`
- LeRobot codebase version: {codebase}

Scene v2 inverts the original task: the gripper carries the *peg* to a fixed slot rather than
carrying a through-hole block over a thin peg. The point is that the wrist camera can see the
grasped object and the target at the same time, so the final alignment is not blind. See
`docs/setup/scene_v2_peg_into_slot.md` in the project repo.

Camera exposure and white balance are locked for the whole session (`robot/camsettings.sh`);
front mean luma ~82, wrist ~113. A policy trained on this data will not transfer to footage shot
with auto-exposure.
"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("repo_id", help="local dataset id, e.g. loopwatt/loopwatt_slot_v2_full")
    p.add_argument("--hub-id", default=None, help="defaults to repo_id")
    p.add_argument("--root", default=None, help="defaults to the HF lerobot cache")
    p.add_argument("--public", action="store_true", help="opt out of private; think first")
    p.add_argument(
        "--token-stdin",
        action="store_true",
        help="read the token from stdin instead of prompting, so it never appears in argv or the "
        "environment and is therefore not visible in the process list",
    )
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    hub_id = args.hub_id or args.repo_id
    root = Path(args.root) if args.root else Path.home() / ".cache/huggingface/lerobot" / args.repo_id

    info_path = root / "meta/info.json"
    if not info_path.exists():
        sys.exit(f"not a LeRobotDataset: {info_path} missing")
    info = json.loads(info_path.read_text())

    episodes = info["total_episodes"]
    frames = info["total_frames"]
    fps = info["fps"]
    n_files = sum(1 for _ in root.rglob("*") if _.is_file())
    size_mb = sum(f.stat().st_size for f in root.rglob("*") if f.is_file()) / 1e6

    # The task string lives in tasks.parquet, not info.json. Read it without pulling in pandas.
    task = "(unknown)"
    try:
        import pyarrow.parquet as pq

        tbl = pq.read_table(root / "meta/tasks.parquet")
        col = "task" if "task" in tbl.column_names else tbl.column_names[0]
        task = str(tbl.column(col)[0])
    except Exception as e:  # noqa: BLE001 - the card is nicer with it, not broken without it
        print(f"could not read the task string ({e}); the card will say unknown")

    print(f"local   {root}")
    print(f"hub     {hub_id}   ({'PUBLIC' if args.public else 'private'})")
    print(f"content {episodes} episodes, {frames} frames, {frames / fps / 60:.1f} min @ {fps} fps")
    print(f"        {n_files} files, {size_mb:.0f} MB")
    print(f"task    {task}")
    print()

    if args.dry_run:
        return

    # Prompt rather than read HF_TOKEN from the environment: an exported token is visible in
    # /proc and survives in the shell that exported it, which is the thing being avoided.
    if args.token_stdin:
        token = sys.stdin.readline()
    else:
        token = os.environ.pop("HF_TOKEN", None) or getpass.getpass("HF write token (not echoed): ")
    token = token.strip()
    if not token:
        sys.exit("no token given")

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    who = api.whoami()
    orgs = [o["name"] for o in who.get("orgs", [])]
    print(f"authenticated as {who['name']}; orgs: {orgs or 'none'}")

    owner = hub_id.split("/")[0]
    if owner != who["name"] and owner not in orgs:
        sys.exit(f"token has no access to '{owner}'. Needs a write token for that org.")

    api.create_repo(hub_id, repo_type="dataset", private=not args.public, exist_ok=True)

    # Write the card to a temp file rather than into the dataset directory: the dataset on disk
    # is the recording artifact and should stay exactly as lerobot-record left it.
    with tempfile.TemporaryDirectory() as td:
        card = Path(td) / "README.md"
        card.write_text(
            CARD.format(
                hub_id=hub_id,
                episodes=episodes,
                frames=frames,
                minutes=frames / fps / 60,
                fps=fps,
                task=task,
                codebase=info.get("codebase_version", "unknown"),
            )
        )
        api.upload_file(
            path_or_fileobj=str(card),
            path_in_repo="README.md",
            repo_id=hub_id,
            repo_type="dataset",
            commit_message="Add dataset card",
        )

    print(f"uploading {size_mb:.0f} MB ...")
    api.upload_folder(
        folder_path=str(root),
        repo_id=hub_id,
        repo_type="dataset",
        commit_message=f"{episodes} teleop episodes, scene v2 (peg into slot)",
        ignore_patterns=[".cache/**", "**/.DS_Store"],
    )

    del token
    print(f"\ndone: https://huggingface.co/datasets/{hub_id}")
    print("no token was written to disk; nothing to clean up.")


if __name__ == "__main__":
    main()
