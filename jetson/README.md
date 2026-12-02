# Jetson environments

Two Python environments on the AGX Orin (JetPack 6.0 / L4T R36.3, CUDA 12.2):

| Env | Python | torch | Used for |
|---|---|---|---|
| `~/lerobot/.venv` | 3.12 | 2.11 CPU-only build (can't use the Jetson GPU) | recording, teleop, calibration (`lerobot-record`) |
| `~/lw310` | 3.10 | NVIDIA JetPack 6.0 build `2.4.0a0+07cecf4168.nv24.05` (GPU) | benchmarks (`bench/`), policy inference |

`~/lw310` exists because NVIDIA's GPU torch wheel for JetPack 6.0 is Python 3.10 only, and LeRobot
requires 3.12. `setup_lw310.sh` rebuilds it from scratch:

- **torch:** NVIDIA's wheel from `developer.download.nvidia.com/compute/redist/jp/v60/pytorch/`.
- **torchvision 0.18.1:** built from source against that torch.
- **diffusers 0.33.1:** pinned, the newest that works with torch 2.4.
- **LeRobot:** a copy of `~/lerobot/src/lerobot` at commit `53feaef3`, with `lerobot_py310.patch` applied.

## Changes made to `~/lw310` on 2026-11-30

`bench/smolvlm_prefix_bench.py` needs `transformers`, which the env did not have. Installed under
the env's own constraints file so the GPU torch and numpy pins could not move:

```bash
~/lw310/bin/pip install --no-cache-dir -c ~/lw310/constraints.txt "transformers>=4.50,<4.56" num2words pillow
```

Verified after: `torch 2.4.0a0+07cecf4168.nv24.05` with `cuda True`, `numpy 1.26.4` — both
unchanged. **Side effect worth knowing:** pip downgraded `huggingface_hub` 1.33.0 → 0.36.2 and added
`tokenizers 0.21.4`, because transformers 4.55 caps the hub version. The constraints file pins only
torch and numpy. Nothing in `bench/` uses the hub API that changed, and `~/lerobot/.venv` (which
does the dataset uploads) is untouched, but restore with
`~/lw310/bin/pip install "huggingface_hub==1.33.0"` if something breaks.

`transformers` on this board is capped at **4.55** by torch 2.4, while the Mac runs 5.22. The two
differ in API (`torch_dtype=` vs `dtype=` on `from_pretrained`), so any script meant to run on both
has to handle it.

## Changes made to the Nano env (`/data/venvs/loopwatt`) on 2026-12-01

The sudo prereqs in `setup_lw310_nano.sh` were already done: cuDSS 0.7.1 is in
`/usr/local/cuda/lib64`, `/data` is the 916 GB NVMe, `/data/lerobot` is cloned, and the env has
**torch 2.11.0 with CUDA**. Only two additions were needed for `bench/smolvlm_prefix_bench.py`:

```bash
/data/venvs/loopwatt/bin/pip install --no-cache-dir -c /data/venvs/loopwatt/constraints.txt \
  "transformers>=4.50,<4.56" num2words pillow
/data/venvs/loopwatt/bin/pip install --no-cache-dir --ignore-installed \
  -c /data/venvs/loopwatt/constraints.txt "scipy>=1.13"
```

`transformers` is pinned to the same 4.55.4 as the AGX so the two boards measure the same model
code, even though the Nano's torch could take a newer one.

**The scipy line is not optional, and the reason is worth knowing.** The env was created with
`--system-site-packages` (so JetPack's TensorRT bindings are visible), which also exposes the
system `scipy 1.8.0` from `/usr/lib/python3/dist-packages`. That version does `from numpy import Inf`,
removed in numpy 2, and the env has numpy 2.2.6 — so importing `transformers` dies inside
`transformers.loss.loss_utils`. A plain `pip install scipy` reports "already satisfied" because it
sees the system one; `--ignore-installed` is what forces a copy into the venv where it shadows it.

Same `huggingface_hub` downgrade as the AGX (to 0.36.2, capped by transformers 4.55), and here it
also warns that `datasets 5.2.0` wants >=1.31.0. Nothing in `bench/` uses it; restore with
`pip install "huggingface_hub==1.33.0"` if a dataset script breaks.

## What `lerobot_py310.patch` changes
The patch changes syntax and imports only. **No model code changes**, so the Diffusion Policy and ACT
networks match what `lerobot-train` builds.
- Python 3.12 syntax rewritten for 3.10: `type X = ...` aliases, `def f[T](...)` and `class C[T]`
  generics.
- `typing.Self` / `Unpack` / `NotRequired` imported from `typing_extensions`.
- `enum.StrEnum` replaced by a small `str, Enum` shim.
- `policies/__init__.py` imports only the ACT and Diffusion configs. The other policies pull in code
  that needs newer torch (`torch.distributed` checkpointing, newer diffusers models).

Check that the patch still reproduces the env:
`cp -r ~/lerobot/src/lerobot /tmp/x && patch -p1 -d /tmp/x < jetson/lerobot_py310.patch && diff -rq /tmp/x ~/lw310/src/lerobot`.

## Running a policy on the arm from `~/lw310` (`py310_fix.py`)
`lerobot_py310.patch` covers only what the *policies* import. Driving the arm goes through
`lerobot.scripts.lerobot_rollout`, which also pulls `lerobot.datasets` and `lerobot.rollout`, and
those evaluate py3.12-only generics in annotations. `py310_fix.py` applies the rest, idempotently:

- `from __future__ import annotations` in the modules of `datasets/ rollout/ utils/ envs/`, so
  annotations are never evaluated at import time. This removes the whole class of errors at once.
- The `ImageWriterQueue` alias in `datasets/image_writer.py` becomes `typing.Any`, because
  `queue.Queue[...]` is not subscriptable before 3.12 and an alias assignment is a real expression
  that `__future__` cannot defer.

It deliberately **skips anything under `scripts/`**. draccus reads the config class off the
`@parser.wrap()` function annotation, so a deferred annotation hands it the string `"RolloutConfig"`
and the CLI dies with `'RolloutConfig' is not a module, class, method, or function`.

It also needs these in the env, which `setup_lw310.sh` does not yet install:
```bash
~/lw310/bin/pip install -c ~/lw310/constraints.txt opencv-python feetech-servo-sdk pyserial deepdiff datasets av
~/lw310/bin/python jetson/py310_fix.py
```

**Use pip's OpenCV, not JetPack's.** Symlinking `/usr/lib/python3.10/dist-packages/cv2` into the env
looks tempting and fails in a way that is hard to read: that build has `v4l/v4l2: NO` and only
GStreamer, and GStreamer ignores `CAP_PROP_FRAME_WIDTH` and `CAP_PROP_FOURCC`. The camera then stays
at its native resolution and LeRobot aborts with
`failed to set capture_width=640 (actual_width=1920)`. The pip wheel has `v4l/v4l2: YES`.

Cameras: address them by their stable `/dev/v4l/by-id/...` paths, not integer indices, which shift
with enumeration order. `robot/camsettings.sh` has the two paths, and
`docs/setup/camera_settings.txt` records which is `front` and which is `wrist` -- getting that pair
backwards feeds the wrist image in as the overhead view and the policy fails every trial. Run
`robot/camsettings.sh` before every session: exposure and white balance reset on replug and reboot,
and unlocked auto-exposure took the overhead view to mean luma 245 of 255 against the 100 it was
recorded at.
These edits live in `~/lw310/src/lerobot`, so they survive reboots; only a rebuild of the env loses
them. Folding them into `setup_lw310.sh` and regenerating `lerobot_py310.patch` is still TODO, and
the Nano will need them too.
