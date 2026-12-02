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

## Screening a candidate knob

Before spending rollouts on a knob, measure what it does to latency. `knob_screen.py` sweeps
resolution and camera subset on one frozen mid-task observation and reports
`L = prefix + per_step * K` per cell, with no policy rollouts at all:

```bash
LIBERO_CONFIG_PATH=.libero .venv/bin/python knob_screen.py --rounds 6
```

Why this comes first: measured latency is 311 ms, i.e. `d=7` at 20 Hz, and success is already 0/10
at `d>=5`. So a knob that does not move `L` cannot matter, whatever it does to accuracy, and that
is answerable in seconds per cell. Results go to `results/knob_screen.csv`.

Cells are measured **round-robin** across `--rounds` passes, not one at a time. Sustained MPS load
throttles: measured sequentially, the reference cell drifted 304 -> 610 ms over fifteen cells and
the fitted per-step cost came out non-monotonic in resolution. The `l_k1_iqr_ms` column is the
check — the script warns if any cell's IQR exceeds 25% of its median.

The `dev_*` columns compare each cell's chunk against the reference cell's in normalized action
space, against a measured sampling-noise floor. Read them **in one direction only**: large means
the knob changed what the policy does, small proves nothing. It is a tripwire that saves rollouts
on dead cells, not a ranking.

### The knob flags

```bash
LIBERO_CONFIG_PATH=.libero .venv/bin/python libero_rollout.py \
  --k 1 --ta 10 --res 128 --cameras wrist --async-delay 83.5
```

| flag | knob |
|---|---|
| `--res N` | `resize_imgs_with_padding`; the lever on the VLM prefix, which is 91% of latency at K=1. 0 keeps the checkpoint's 512. |
| `--cameras both\|agentview\|wrist` | drop a camera to remove its vision tokens. `agentview` = main only, `wrist` = eye-in-hand only. |
| `--rtc guided` | real-time chunking: hold the `d` actions committed during inference fixed and guide the rest toward continuity with them. Needs an explicit `--async-delay`, because RTC is only ever compared against plain chunking at the same `d`. |
| `--rtc-weight W` | RTC's `max_guidance_weight`, the continuous knob inside it. |

Each sweep script carries, in its header, the result that motivated it and the prediction it would
falsify. Read them in order — they are the session's reasoning, not just its commands:

| script | question | output |
|---|---|---|
| `run_knob_sweep.sh` | resolution, cameras, RTC vs plain at d=7 | `results/knob_rollouts.csv` |
| `run_knob_sweep2.sh` | RTC at its own latency, VLM depth, RTC's internal knobs | `results/knob_rollouts2.csv`, `results/depth_screen.csv` |
| `run_knob_sweep3.sh` | the staleness curve with the time base **aligned** | `results/aligned_staleness.csv` |
| `run_knob_sweep4.sh` | is the constraint the deadline (`d<=T_a`) or staleness? | `results/deadline_vs_staleness.csv` |
| `run_knob_sweep5.sh` | does RTC guidance help past the d=10 cliff? | `results/delay_tolerance.csv` |
| `run_headline.sh` | **the headline table**: naive vs aligned at the Nano's d=10, n=20, fresh seed | `results/headline.csv` |

**Do not edit a sweep script while it is running.** Bash reads scripts incrementally, so appending
cells to a running one silently loses them — two attribution cells were lost that way and had to be
re-run in sweep 3.

Compare any set of result files, with Wilson intervals, energy per success and paired McNemar on
every pair that differs in exactly one knob:

```bash
python ../analysis/knob_compare.py results/*.csv
```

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
- **Align the chunk's time base to the wall clock, or you will measure a staleness cliff that is
  not there.** A chunk computed from `obs(s)` becomes available at `s+d`, so the action for step
  `s+d` is chunk index **d**, not index 0. Handing the policy a stale observation and letting its
  own queue run (`QueuedPolicy`) executes index 0 and therefore replays an action intended for `d`
  steps ago. The cost is enormous and silent: the naive model collapses between d=2 and d=5,
  the aligned one (`RtcPolicy`) is flat at 6-7/10 to **d=10** on the same task, same delays, same
  seeds. Both are kept — the naive one is the baseline published evals implicitly assume — but only
  the aligned one describes hardware.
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
