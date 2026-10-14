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
