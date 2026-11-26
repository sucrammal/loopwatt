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

### Watching a rollout

```bash
LIBERO_CONFIG_PATH=.libero .venv/bin/python libero_rollout.py \
  --k 1 --ta 10 --episodes 1 --video-dir out/videos
```

Writes `out/videos/<suite>_t<task>_k<K>_ta<Ta>_ep<n>_<ok|fail>.mp4`: both cameras side by side,
rotated upright, **taken from the observation the policy was actually given** rather than from a
separate render pass. If the video looks wrong, the policy got wrong frames — which is exactly the
bug that cost a day here.

One trial at every K:

```bash
for K in 1 2 3 4 5 6 7 8 9 10; do
  LIBERO_CONFIG_PATH=.libero .venv/bin/python libero_rollout.py \
    --k $K --ta 10 --episodes 1 --video-dir out/videos
done
```

Every episode index maps to a fixed initial state, so `--episodes 1` is the *same* starting
condition at every K and the videos are directly comparable.

Recording costs time, so `--video-episodes N` limits it to the first N episodes of a run.

### Paired design

Each task ships 50 fixed initial states. Reusing the same ones across every K makes the K
comparison paired, which is a large gain in power over independent sampling at the episode counts
we can afford. `--episodes n` always takes the first n init states, in order, so runs at different
K are comparable by construction.

## Gotchas found the hard way

- **Rotate the images 180 degrees, not a vertical flip.** `obs["agentview_image"][::-1, ::-1]`.
  The source of truth is `lerobot/sim/integrations/utils.py::canonical_observation`: *"With
  `flip_images`, images are rotated by 180 degrees, as LIBERO needs."* A vertical flip alone
  leaves the scene mirrored left-right, looks perfectly plausible to a human, raises no error,
  and cost ~40 points of success rate here before it was caught.
- **Settle before acting.** Objects are dropped into place on reset; step ~10 no-ops first or the
  first observations show a scene still in motion.
- **The shipped preprocessor pins `device="cuda"`.** Override it or every batch lands on a device
  the policy is not on.
- **`torch.mps.synchronize()` before stopping the clock.** MPS dispatch is async, so an untimed
  latency measurement on Mac reads near zero.
- **`spawn`, not `fork`,** for parallel workers. GL contexts do not survive `fork` on macOS.
- **`n_action_steps` ships as 1**, meaning the checkpoint replans every control step. At 20 Hz that
  is a 50 ms deadline and ~300 inferences per episode. Raise it.


## Known-good reference, so a broken harness is obvious

Published numbers for `HuggingFaceVLA/smolvla_libero` on LIBERO-Spatial, used here as the target a
correct harness must reproduce (sources below -- third-party reproductions, not the SmolVLA paper):

| setting | success | n |
|---|---|---|
| `n_action_steps=1`, `num_steps=1` | 81.5% | 200 |
| `n_action_steps=1`, `num_steps=10` ("official-style default") | 75.5% | 200 |
| `n_action_steps=10`, released checkpoint, all 10 tasks | 80.0% | 100 |
| `n_action_steps=10`, released checkpoint, **task 0 only** | **10/10** | 10 |

That last row is the sharpest single check: task 0 at `n_action_steps=10` should be near-perfect.
Anything in the 30-40% range means a preprocessing bug, not a tuning choice.

**Flow-step ablation** (`n_action_steps=10`, same source): success *falls* as `num_steps` rises --
1 -> 80.5%, 2 -> 74.0%, 4 -> 66.0%, 10 -> 65.5%. More compute is less accurate for this policy.
See `docs/libero_plan.md` for what that does to the premise.

**`n_action_steps` ablation** (`num_steps=1`): 1 -> 81.5%, 2 -> 78.5%, 5 -> 82.0%, 10 -> 80.5%.
Flat within noise over that range.

Other reported mismatch sources worth checking before blaming the policy: MuJoCo version (LIBERO
issue #88 -- 3.3.3+ darkens floors; the reproduction pins 3.3.2, this venv has 3.8.1), camera key
mismatches (LeRobot #2731), and an init-state cap when batching evals (LeRobot #2850).

Sources: [zuoxingdong's reproducible eval notes](https://huggingface.co/blog/zuoxingdong/smolvla-libero-spatial-eval),
[zkhong-kkk/smolvla-libero-finetuning](https://github.com/zkhong-kkk/smolvla-libero-finetuning).
