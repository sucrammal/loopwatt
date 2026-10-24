"""Extend the py3.10 fixes in ~/lw310/src/lerobot to the dataset + rollout path.

jetson/lerobot_py310.patch only covered what the policies import. lerobot-rollout also pulls
lerobot.datasets and lerobot.rollout, which evaluate py3.12-only generics in annotations.

Two kinds of fix, neither touching logic:
  1. `from __future__ import annotations` in the modules of those packages, so annotations are never
     evaluated at import time. This removes the whole class of errors at once.
  2. A short explicit list for module-level type *alias assignments*, which __future__ cannot defer
     because they are real expressions, not annotations.

IMPORTANT: the future import must NOT go into a CLI entry point under scripts/, which draccus
introspects at runtime. draccus
reads the config class off a function annotation (`@parser.wrap()` on `def rollout(cfg: RolloutConfig)`),
and a deferred annotation hands it the string "RolloutConfig" instead of the class, which fails with
"'RolloutConfig' is not a module, class, method, or function". Such files are skipped, and `--revert`
takes the import back out of a package it should never have been added to.

Run: ~/lw310/bin/python jetson/py310_fix.py                 # apply, then report the next import error
     ~/lw310/bin/python jetson/py310_fix.py --revert utils  # undo for one package
"""
import re
import subprocess
import sys
from pathlib import Path

SRC = Path.home() / "lw310/src/lerobot"
PKGS = ("datasets", "rollout", "utils", "envs")  # what the rollout import chain evaluates
REVERT = ("scripts",)   # only the CLI entry points, whose annotations draccus reads at runtime
SKIP_IF = ("parser.wrap(", "@draccus", "draccus.wrap")
FUTURE = "from __future__ import annotations\n"

ALIASES: list[tuple[str, str, str]] = [
    ("datasets/image_writer.py",
     "ImageWriterQueue = (\n    queue.Queue[ImageWriterItem | None] | multiprocessing.queues.JoinableQueue[ImageWriterItem | None]\n)",
     "ImageWriterQueue = typing.Any  # py3.10: Queue/JoinableQueue are not subscriptable at runtime"),
    ("datasets/image_writer.py", "import torch\n", "import typing\n\nimport torch\n"),
]


def add_future(path: Path) -> bool:
    text = path.read_text()
    if FUTURE in text or any(s in text for s in SKIP_IF):
        return False
    m = re.search(r"^(?:import |from )(?!__future__)", text, re.M)
    if not m:
        return False
    path.write_text(text[: m.start()] + FUTURE + "\n" + text[m.start():])
    return True


def drop_future(path: Path) -> bool:
    text = path.read_text()
    if FUTURE not in text:
        return False
    path.write_text(text.replace(FUTURE + "\n", "", 1).replace(FUTURE, "", 1))
    return True


def apply() -> None:
    for rel, old, new in ALIASES:
        p = SRC / rel
        text = p.read_text()
        if new in text or old not in text:
            continue
        p.write_text(text.replace(old, new, 1))
        print(f"alias fix: {rel}")
    for pkg in REVERT:
        n = sum(drop_future(f) for f in sorted((SRC / pkg).rglob("*.py")))
        if n:
            print(f"reverted the future import in {n} files under {pkg}/")
    n = sum(add_future(f) for pkg in PKGS for f in sorted((SRC / pkg).rglob("*.py")))
    print(f"future import now in {n} newly-patched files under {'/, '.join(PKGS)}/")


def check() -> bool:
    ok = True
    for mod in ("lerobot.datasets", "lerobot.rollout", "lerobot.scripts.lerobot_rollout"):
        r = subprocess.run([sys.executable, "-c", f"import {mod}"], capture_output=True, text=True)
        if r.returncode:
            print(f"\n{mod} FAILS:\n" + "".join(r.stderr.strip().splitlines(keepends=True)[-7:]))
            ok = False
        else:
            print(f"{mod} imports OK")
    r = subprocess.run([sys.executable, "-m", "lerobot.scripts.lerobot_rollout", "--help"],
                       capture_output=True, text=True)
    if r.returncode:
        print("\nrollout --help FAILS:\n" + "".join(r.stderr.strip().splitlines(keepends=True)[-7:]))
        ok = False
    else:
        print("rollout --help OK")
    return ok


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--revert":
        print(sum(drop_future(f) for f in sorted((SRC / sys.argv[2]).rglob("*.py"))), "reverted")
        sys.exit(0)
    apply()
    sys.exit(0 if check() else 1)
