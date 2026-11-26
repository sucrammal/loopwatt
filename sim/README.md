# LIBERO simulation workspace

The quality half of the two-stage join, moved into simulation. Design and rationale:
[`../docs/libero_plan.md`](../docs/libero_plan.md). This file is only the commands that work.

Everything here is macOS/arm64 verified. The same commands should work on Linux with
`MUJOCO_GL=egl` instead of the default.

## Setup

lerobot requires Python >= 3.12. **Do not install LIBERO from its upstream repo** — its
`requirements.txt` pins `numpy==1.22.4`, `transformers==4.21.1` and `gym==0.25.2`, none of which
survive 3.12 or SmolVLM2. Use `hf-libero`, the maintained repackaging with loose pins.

```bash
cd sim
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python "lerobot[smolvla,dataset]" hf-libero imageio
```

Note that `lerobot[libero]` carries a `sys_platform == 'linux'` marker, so on a Mac it installs
**no environment at all** and fails silently. `hf-libero` has to be named explicitly.

### LIBERO paths

LIBERO prompts interactively on first import and writes `~/.libero/config.yaml`. To keep the setup
self-contained and non-interactive, point it at a repo-local config instead (git-ignored, because
the paths are absolute):

```bash
SP="$PWD/.venv/lib/python3.12/site-packages/libero/libero"
mkdir -p .libero datasets
printf 'benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s/datasets\nassets: %s/assets\n' \
  "$SP" "$SP" "$SP" "$PWD" "$SP" > .libero/config.yaml
```

Then prefix every command with `LIBERO_CONFIG_PATH=.libero`.

Scene assets (586 files, ~200 MB) download from the Hub to `~/.cache/libero/assets` the first time
an environment is built, which is why the first `OffScreenRenderEnv(...)` takes ~50 s and later
ones are fast.

## Check the renderer first

```bash
LIBERO_CONFIG_PATH=.libero .venv/bin/python smoke_render.py
```

Offscreen rendering is the one thing that decides whether the local track is viable, so it has its
own script with no policy in the way. On the M2 Pro, MuJoCo selects `MUJOCO_GL=cgl` by itself and
it works. Measured: **14.1 env steps/s** with two 256x256 cameras, i.e. 0.7x realtime at LIBERO's
20 Hz control rate, sim only.

It writes `out/*.png`. **Look at them.** MuJoCo renders bottom-up, so frames must be flipped before
they reach the policy; an unflipped frame produces no error anywhere, just a quietly lower success
rate.

## Rollouts

```bash
LIBERO_CONFIG_PATH=.libero .venv/bin/python libero_rollout.py \
  --suite libero_spatial --task-id 0 --k 10 --ta 10 --episodes 5
```

`--k` sets `num_steps` (flow-matching integration steps, the analog of DDIM steps) and `--ta` sets
`n_action_steps` (actions executed per inference, capped by `chunk_size` = 50). Both are
inference-time settings on `HuggingFaceVLA/smolvla_libero`, so one checkpoint covers the whole grid
and nothing needs retraining to sweep them.

Rows land in `results/libero_rollouts.csv`: one per episode, with success, step count, and the
median/p99 of the inference latencies actually paid. Power is **not** measured here — it comes from
the Jetson grid in `../results/chunk_bench.csv`.

### Paired design

Each task ships 50 fixed initial states. Reusing the same ones across every K makes the K
comparison paired, which is a large gain in power over independent sampling at the episode counts
we can afford. `--episodes n` always takes the first n init states, in order, so runs at different
K are comparable by construction.

## Gotchas found the hard way

- **Flip the images.** `obs["agentview_image"][::-1]`. Silent failure otherwise.
- **Settle before acting.** Objects are dropped into place on reset; step ~10 no-ops first or the
  first observations show a scene still in motion.
- **The shipped preprocessor pins `device="cuda"`.** Override it or every batch lands on a device
  the policy is not on.
- **`torch.mps.synchronize()` before stopping the clock.** MPS dispatch is async, so an untimed
  latency measurement on Mac reads near zero.
- **`spawn`, not `fork`,** for parallel workers. GL contexts do not survive `fork` on macOS.
- **`n_action_steps` ships as 1**, meaning the checkpoint replans every control step. At 20 Hz that
  is a 50 ms deadline and ~300 inferences per episode. Raise it.
