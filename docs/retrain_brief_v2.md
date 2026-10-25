# Retrain brief v2 — for Mikul / Shawn

After 40 real trials (DP PyTorch K=8 0/10, DP K=4 1/10, DP TRT-hybrid K=16 3/10, ACT 0/10) we traced
the failures to four config bugs. All of them are training-side.

**Train on the new dataset: `loopwatt/loopwatt_slot_v2_full`** (private, 76 episodes, 43,121 frames,
24.0 min @ 30 fps, task string `Pick up the yellow block and insert it into the slot`). It replaces
`loopwatt/loopwatt_peg` for every run below.

Two things changed at once, which is deliberate but worth stating plainly so nobody reads a
success as evidence for the wrong cause: the config bugs below are fixed **and** the scene was
inverted (the gripper now carries the peg to a fixed slot instead of lowering a through-hole block
over a thin peg, so the wrist camera sees the grasped object and the target together — see
`docs/setup/scene_v2_peg_into_slot.md`). If the retrain succeeds we will not know from this run
alone how much came from which. That is an acceptable trade at this point in P1, because the
runtime result does not depend on it: R1/G5 needs *a* policy that succeeds often enough to measure
energy per success, not an attribution of why it succeeds.

Line numbers are LeRobot at commit `53feaef37b67` (`src/lerobot/`), which is what the AGX runs.
**There is no `0.6.2` on PyPI** — releases stop at 0.6.1 and the "0.6.2" the AGX reports is a git
checkout's dev version, so pin the commit as the install command below does.

## Bug 1 — Diffusion Policy is trained on padded targets at exactly the insertion phase

`configuration_diffusion.py:118` ships `drop_n_last_frames: int = 7`, and the comment on that line
gives the formula it came from: `horizon - n_action_steps - n_obs_steps + 1`. 7 is the value for the
**pusht default** (16 - 8 - 2 + 1). Our checkpoint is horizon 32 / n_action_steps 16 / n_obs_steps 2,
which wants **15**. The default was never updated, so `EpisodeAwareSampler` kept 8 extra start
indices per episode whose action window runs past the end of the episode.

That alone would be survivable if the loss ignored the padded part, but
`configuration_diffusion.py:156` sets `do_mask_loss_for_padding: bool = False`, and
`modeling_diffusion.py:405` only applies `in_episode_bound = ~batch["action_is_pad"]` when that flag
is on. So DP was trained to *regress the padding* — copy-held final actions — on 8 samples per
episode, all of them anchored in the last second of the demo. That is the release-and-insert phase.

This matches the observed behaviour exactly: pick and approach are clean, mating fails.

### The formula does not eliminate padding, and this is the part to get right

`drop_n_last_frames` alone cannot fix this, and it is worth being precise because it is easy to set
the number and assume the job is done.

`action_delta_indices` is `range(1 - n_obs_steps, 1 - n_obs_steps + horizon)`
(`configuration_diffusion.py:255`), so a sample at index `i` needs actions out to
`i + horizon - n_obs_steps`. `EpisodeAwareSampler` keeps `i <= to - drop_n_last_frames - 1`
(`sampler.py:87`). Padding is eliminated only when

    drop_n_last_frames >= horizon - n_obs_steps

which is **30** at horizon 32 and **62** at horizon 64. The shipped formula
`horizon - n_action_steps - n_obs_steps + 1` gives 15 and 47. The gap is
`n_action_steps - 1 = 15` either way, independent of horizon: **15 padded windows per episode
survive any correct value of `drop_n_last_frames`**, and they are the 15 anchored closest to the
end of the episode — the release-and-insert phase.

That is what upstream's comment on line 116 actually says: it "avoids excessive padding", not all of
it. The original is not trying to eliminate padding, it is trying to keep enough training windows to
be worth sampling.

So `do_mask_loss_for_padding` is not a safety net on the arithmetic. It is **the** fix; the
`drop_n_last_frames` correction only reduces how much it has to mask.

**Fix (do both, and the second one is the load-bearing one):**
- `--policy.do_mask_loss_for_padding=true`. Without it, no value of `drop_n_last_frames` stops DP
  regressing copy-held padding at the insertion phase.
- `--policy.drop_n_last_frames=47` for horizon 64 (64 - 16 - 2 + 1), or `15` if you stay at horizon
  32. Raising it to the full 62 / 30 would eliminate padding outright, but it also throws away every
  window anchored in the last two seconds, which is the phase we most need represented. Keep the
  formula's value and mask the loss.

## Bug 2 — ACT was configured as if it were a Diffusion Policy

`configuration_act.py:85-86` default to `chunk_size: int = 100` and `n_action_steps: int = 100`. Ours
was trained at `chunk_size=32, n_action_steps=16`. ACT's whole design is the long chunk — at 30 fps,
100 steps is ~3.3 s of committed motion, and 32 is ~1 s. With `temporal_ensemble_coeff=None`
(`configuration_act.py:119`, the default) there is nothing smoothing the chunk boundaries either, so
a short-chunk ACT without ensembling gets the compounding-error behaviour ACT exists to avoid.

Note ACT has no `drop_n_last_frames` field, and `modeling_act.py:149` masks padded actions out of
the L1 loss unconditionally. **Bug 1 never applied to ACT.** That is why the two policies fail
differently, and it is good evidence that the dataset itself is fine.

Add to that `optimizer_lr: float = 1e-5` (`configuration_act.py:126`) with only 50k steps, and ACT
was both mis-shaped and undertrained.

**Fix:** retrain ACT at its native `chunk_size=100`. This costs us nothing on the LoopWatt side — we
sweep `n_action_steps` at inference anyway, and a longer chunk *widens* the usable T_a range, since
the staleness constraint is `T_a + d <= chunk_size - (n_obs_steps - 1)`. At chunk_size 32 we could
barely fit T_a=16; at 100 we get T_a=32 with room to spare.

## Bug 3 (DP) — no EMA

`EMAConfig.enable` is `False` (`configs/default.py:195`), and its own docstring says what that
costs:

> Standard practice for diffusion-style policies (Chi et al. 2023, "Diffusion Policy", section
> V.D): the reference implementation enables it in every config and evaluates the EMA weights. Off
> by default here because it keeps a second full copy of the parameters in memory.

So v1 trained a diffusion policy without the weight averaging its reference implementation treats
as mandatory. The only cost of fixing it is one extra copy of the parameters in GPU memory.

**Fix:** `--ema.enable=true`.

**Then evaluate `<repo_id>-ema`, not `<repo_id>`.** The averaged weights are pushed to a sibling
repo (`lerobot_train.py:1136`) while the repo root gets the live weights. Every periodic checkpoint
also carries a loadable `pretrained_model_ema/` (`:1032`), and the shadow is restored on `--resume`
(`:860`), so this does not weaken crash recovery.

Not for ACT: EMA is a diffusion-policy practice and ACT's reference implementation does not use it.

## Bug 4 (both) — undertrained

`configs/train.py:142` defaults to `steps: int = 100_000`. DP ran 30k, ACT ran 50k. Go to at least
100k for both; DP commonly wants 200k.

One caveat on step count: `push_to_hub` fires at `lerobot_train.py:1120`, **after** the training
loop. A run that is killed part-way has put nothing on the Hub, so a completed 100k run beats a
200k one that does not finish.

A second caveat, found after this brief was first written. Mikul's held-out sweep on
`loopwatt_peg_diffusion_h64` (horizon 64, 30k steps, trained on 60 of 65 v1 episodes) shows a
**3.2x action-error gap between training and held-out episodes**, consistent across all five phases
(`docs/P1_results.md`). So that checkpoint was already overfitting at 30k steps on 60 episodes.
Still go to 100k — the padding-mask fix changes what is being learned, and EMA is itself a
regularizer, so the old curve does not transfer — but **watch the held-out loss rather than assuming
more steps is better**, and treat 200k as something to justify from the curve, not a default. If the
v2 runs show the same gap at 76 episodes, the dataset size is the binding constraint and no amount of
config correction will close it.

## Commands

RunPod setup. Pin LeRobot to the commit rather than a release: every line number and default in this brief is
that commit, and a PyPI release can move a default under you.

```bash
pip install "lerobot[all] @ git+https://github.com/huggingface/lerobot.git@53feaef37b67" && hf auth login   # needs loopwatt org read access
cd /workspace
```

```bash
# Diffusion -- horizon 64 so T_a=32 is reachable, padding masked, 200k steps
nohup lerobot-train \
  --dataset.repo_id=loopwatt/loopwatt_slot_v2_full \
  --policy.type=diffusion \
  --policy.horizon=64 \
  --policy.n_action_steps=16 \
  --policy.n_obs_steps=2 \
  --policy.drop_n_last_frames=47 \
  --policy.do_mask_loss_for_padding=true \
  --policy.noise_scheduler_type=DDIM \
  --policy.num_inference_steps=16 \
  --policy.crop_shape="[432,576]" \
  --policy.use_amp=true --policy.device=cuda \
  --ema.enable=true \
  --policy.push_to_hub=true --policy.repo_id=loopwatt/slot_v2_diffusion_h64 \
  --output_dir=outputs/train/slot_v2_diffusion_h64 --job_name=slot_v2_diffusion_h64 \
  --batch_size=64 --num_workers=16 \
  --steps=200000 --save_freq=10000 --log_freq=100 \
  --wandb.enable=true --wandb.project=loopwatt --wandb.mode=online \
  > slot_v2_diffusion_h64.log 2>&1 &

# ACT -- native chunk size, 100k steps
nohup lerobot-train \
  --dataset.repo_id=loopwatt/loopwatt_slot_v2_full \
  --policy.type=act \
  --policy.chunk_size=100 \
  --policy.n_action_steps=16 \
  --policy.use_amp=true --policy.device=cuda \
  --policy.push_to_hub=true --policy.repo_id=loopwatt/slot_v2_act_c100 \
  --output_dir=outputs/train/slot_v2_act_c100 --job_name=slot_v2_act_c100 \
  --batch_size=64 --num_workers=16 \
  --steps=100000 --save_freq=10000 --log_freq=100 \
  --wandb.enable=true --wandb.project=loopwatt --wandb.mode=online \
  > slot_v2_act_c100.log 2>&1 &
```

`save_freq=10000` rather than 5000: at 200k steps that is 20 checkpoints instead of 40, and a DP
checkpoint at horizon 64 is 3.3 GB (1.1 GB of weights plus 2.2 GB of optimizer state), roughly
doubled with EMA. On a 50 GB disk that fills up, so prune as you go or raise `save_freq`.

Lower `--num_workers` to 8 on a many-core machine. torch sizes its intra-op thread pool from the
core count and every dataloader worker inherits it, so on a 224-core box `--num_workers=16` asks
for thousands of threads and training dies with `RuntimeError: can't start new thread` about a
minute in. Setting `OMP_NUM_THREADS=8` first lets you raise the worker count again.

When you evaluate, pull **`loopwatt/slot_v2_diffusion_h64-ema`** for DP.

Keep `crop_shape=[432,576]` on the DP run: the TensorRT engine and the whole power grid were built
at that shape, and changing it invalidates both.

The dataset is **private** — people move through the background of the front camera. You need to be
in the `loopwatt` org, or `hf auth login` with a read token that has access, before `lerobot-train`
can resolve the `repo_id`.

## What the scene change already fixed, and what it did not

The v1 brief listed three difficulty drivers that training could not touch. Two are gone in
`loopwatt_slot_v2_full`:

- **Blind final alignment.** v1 carried a through-hole block *over* a thin peg, so the block
  occluded the target at exactly the moment precision was needed. v2 carries the peg to a slot in a
  vertical plate, and the wrist camera sees the grasped peg and the slot in the same frame — visible
  in the ep002 contact sheet at 33%.
- **Contrast.** Yellow block against the red plate, both against the mat, rather than yellow on tan.

What remains:

- **The ~90 degree wrist reorientation on a 5-DOF SO-100** is unchanged. It is intrinsic to the arm,
  not the scene.
- **Positional coverage is narrow by design.** 76 episodes vary the block's start across the marked
  band with the plate fixed, which buys density over a modest region rather than thin coverage of
  the whole board. A policy from this data should not be expected to generalise to a moved plate.
- **One episode is from a separate session.** Episode 0 was recorded at 22:30 before an empty-buffer
  crash ended that run (right arrow fired twice; `lerobot_record.py:552` calls `save_episode()`
  unconditionally); episodes 1-75 are the resumed session. Same fixture, same locked exposure, so it
  is sound — noted only because the episode boundary is also a session boundary.
