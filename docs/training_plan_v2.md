# Training plan v2 — run this overnight on RunPod

Retrain DP and ACT on `loopwatt/loopwatt_slot_v2_full` with four config fixes. This doc is the
operational version: what to run, in what order, and what to check. The *diagnosis* of why each fix
is needed is in `retrain_brief_v2.md` — read that if you want the evidence, this one if you want to
launch.

Everything below is LeRobot **0.6.2**. Pin it. Every line number and default cited here is from that
version, and `pip install -U` can move a default underneath you.

---

## TL;DR

```bash
pip install "lerobot[all]==0.6.2"
hf auth login                      # needs write access to the loopwatt org
git clone <this repo> /workspace/loopwatt && cd /workspace/loopwatt
bash train/run_overnight.sh
```

Then watch the first ten minutes (see [Before you go to sleep](#before-you-go-to-sleep)) and leave
it. In the morning you want `loopwatt/slot_v2_diffusion_h64-ema` and
`loopwatt/slot_v2_act_c100` on the Hub.

---

## The four fixes, and why

| # | Fix | Flag | Why |
|---|---|---|---|
| 1 | Mask the padded loss | `--policy.do_mask_loss_for_padding=true` | **The important one.** DP was trained to regress copy-held padding at the insertion phase. |
| 2 | Correct `drop_n_last_frames` | `--policy.drop_n_last_frames=47` | Default is 7, the pusht value. Reduces how much fix 1 has to mask. |
| 3 | Enable EMA | `--ema.enable=true` | Standard for diffusion policies and **off by default in LeRobot**. Our v1 run had none. |
| 4 | Train long enough | `--steps=...` | DP ran 30k, ACT 50k. LeRobot's own default is 100k. |

### Fix 1 — mask the padded loss (DP only)

`action_delta_indices` is `range(1 - n_obs_steps, 1 - n_obs_steps + horizon)`
(`configuration_diffusion.py:255`), so a sample at index `i` needs actions out to
`i + horizon - n_obs_steps`. `EpisodeAwareSampler` keeps `i <= to - drop_n_last_frames - 1`
(`sampler.py:87`). Padding disappears only when `drop_n_last_frames >= horizon - n_obs_steps`, which
is **62** at horizon 64 — not the 47 the shipped formula gives.

The shortfall is always `n_action_steps - 1 = 15`, whatever the horizon. So **15 windows per episode
keep padded targets no matter what you set `drop_n_last_frames` to**, and they are the 15 anchored
closest to the end of the episode — the release-and-insert phase, which is exactly where all 40 v1
trials failed.

`do_mask_loss_for_padding` is therefore the fix, not a safety net on the arithmetic
(`modeling_diffusion.py:405` is the only thing that applies `~action_is_pad` to the loss).

Why not just set `drop_n_last_frames=62` and delete the problem? Because it discards every training
window anchored in the last two seconds of each episode, which is the phase we most need
represented. Keep the formula's value, mask the loss.

ACT needs none of this: it has no `drop_n_last_frames` field and `modeling_act.py:149` masks padded
actions out of the L1 loss unconditionally.

### Fix 3 — EMA (DP only)

`EMAConfig.enable` is `False` (`configs/default.py:195`). Its own docstring explains the cost of
that:

> Standard practice for diffusion-style policies (Chi et al. 2023, "Diffusion Policy", section
> V.D): the reference implementation enables it in every config and evaluates the EMA weights. Off
> by default here because it keeps a second full copy of the parameters in memory.

So v1 trained a diffusion policy without the averaging its reference implementation treats as
mandatory. The cost is one extra copy of the parameters in GPU memory, which is noise on a rented
GPU.

**The EMA weights are the ones to evaluate.** They land in two places:

- at the end of training, pushed to a sibling repo `<repo_id>-ema` (`lerobot_train.py:1136`);
- in every periodic checkpoint as `checkpoints/<step>/pretrained_model_ema/`, fully loadable with
  config and processors (`lerobot_train.py:1032-1038`).

The shadow itself is saved to `training_state/` and restored on `--resume`
(`lerobot_train.py:1030`, `:860`), so enabling EMA does not weaken crash recovery.

Not for ACT. EMA is a diffusion-policy practice; ACT's reference implementation does not use it, and
ACT already has its own temporal mechanism in the action chunk.

### Fix 4 — steps, and the horizon choice

DP at `--steps=200000`, ACT at `--steps=100000`. **But read
[Decide the step count from measured throughput](#decide-the-step-count-from-measured-throughput)
before committing** — a completed 100k run beats a 200k run that dies at 150k, because the `-ema`
push only happens after the loop finishes.

DP also moves to `--policy.horizon=64` (from 32). This is not a bug fix, it is for our experiment:
the staleness constraint is `T_a + d <= horizon - (n_obs_steps - 1)`, so horizon 32 caps us at
`T_a=16` with `d <= 15` and makes `T_a=32` unreachable. Sweeping `T_a` jointly with `K` and `S` is
the whole LoopWatt experiment, so we buy the headroom. It costs memory and time per step.

Keep `--policy.crop_shape="[432,576]"` exactly. The TensorRT engine and the entire power grid were
built at that shape and changing it invalidates both. If you hit OOM, reduce `--batch_size` to 32 —
crop shape is not the knob.

---

## Order of operations

`train/run_overnight.sh` handles this. It runs **DP first**, then ACT.

DP first because it is the policy on the critical path: the best v1 result was DP TRT K=16 at 3/10,
ACT was 0/10, and G5 needs one policy at >= 12/20. If only one run finishes, DP is the one you want.

If the pod has two or more GPUs the script runs them in parallel, one per GPU. On a single GPU it
runs them sequentially — concurrent runs on one GPU roughly halve each other's throughput and
invite OOM, so there is nothing to gain.

---

## Before you go to sleep

Ten minutes of attention, then you can leave it.

1. **It got past dataset loading.** The dataset is private; if `hf auth login` did not take, this is
   where it fails.
2. **No OOM in the first 100 steps.** OOM happens immediately or not at all. Drop `--batch_size` to
   32 and relaunch if it does.
3. **W&B is logging.** `--wandb.mode=online`, so you can check loss from your phone.
4. **Note the seconds per step** the script prints at step 200, and do the arithmetic below.

### Decide the step count from measured throughput

The script prints a projected finish time at step 200. Use it:

| Projected DP finish | Do this |
|---|---|
| Comfortably before you wake up | Leave it at 200k. |
| Cuts it close, or runs past | Relaunch at `--steps=100000`. |
| Still running when you wake | Leave it. Resume is sample-exact and the checkpoints are safe. |

The reason to care is specific: the `-ema` push is at `lerobot_train.py:1136`, **after** the training
loop. A run that has not finished has pushed nothing to the Hub. The checkpoint uploader below
exists so that this is an inconvenience rather than a lost night.

---

## Crash safety

Two independent layers, because RunPod instances do get reclaimed.

**Local checkpoints** every `save_freq` steps, under
`outputs/train/<job>/checkpoints/<step>/`, each containing `pretrained_model/` (live weights),
`pretrained_model_ema/` (the ones you want for DP) and `training_state/`. Resume with:

```bash
lerobot-train --config_path=outputs/train/slot_v2_diffusion_h64/checkpoints/last/pretrained_model/train_config.json --resume=true
```

On resume the config is read *from the checkpoint*, so do not re-pass the policy flags — they are
already in `train_config.json`.

**Hub backup.** `train/upload_checkpoints.py` runs alongside training, watches the checkpoints
directory, and uploads each new one into the target repo under `checkpoints/<step>/`. It is a plain
file backup, not a loadable model at the repo root, which is deliberate: it cannot interfere with
the final push. To use one:

```bash
hf download loopwatt/slot_v2_diffusion_h64 --include "checkpoints/100000/pretrained_model_ema/*" --local-dir ./ckpt
lerobot-rollout --policy.path=./ckpt/checkpoints/100000/pretrained_model_ema ...
```

`run_overnight.sh` starts the uploader automatically.

---

## What you should have in the morning

| Repo | Contents | Use |
|---|---|---|
| `loopwatt/slot_v2_diffusion_h64-ema` | DP, EMA weights | **Evaluate this one.** |
| `loopwatt/slot_v2_diffusion_h64` | DP, live weights, plus `checkpoints/` backup | Fallback / comparison. |
| `loopwatt/slot_v2_act_c100` | ACT | Evaluate this one. |

Then on the AGX:

```bash
# DP needs its scheduler config patched to DDIM at a chosen K before a rollout
python runtime/patch_checkpoint.py loopwatt/slot_v2_diffusion_h64-ema --k 16
```

`runtime/README.md` explains why: the published config says `DDPM` with `num_inference_steps: null`,
so a plain `from_pretrained` runs K=100 at ~4.1 s per inference.

---

## What this plan does not settle

The config fixes and the scene inversion land **together**. If the retrain succeeds we will not know
from this run how much came from the training fixes and how much from the scene. That is acceptable
for P1 — R1/G5 needs a policy that succeeds often enough to measure energy per success, not an
attribution — but it is a real gap and should be stated that way in the writeup.

The cheap way to close it later is one extra run: the same four fixes on the **old**
`loopwatt/loopwatt_peg` data. If that also jumps, the fixes did the work; if only the v2 run jumps,
the scene did. No new data collection either way.
