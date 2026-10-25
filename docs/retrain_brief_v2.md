# Retrain brief v2 — for Mikul / Shawn

After 40 real trials (DP PyTorch K=8 0/10, DP K=4 1/10, DP TRT-hybrid K=16 3/10, ACT 0/10) we traced
the two failure modes to two separate config bugs. Both are training-side.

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

Line numbers are LeRobot 0.6.2 (`src/lerobot/`).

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

**Fix (do both):**
- `--policy.drop_n_last_frames=47` for horizon 64 (64 - 16 - 2 + 1), or `15` if you stay at horizon 32.
- `--policy.do_mask_loss_for_padding=true` — this makes the result correct regardless of whether the
  arithmetic above is right, so it is worth setting even with the first fix in place.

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

## Bug 3 (both) — undertrained

`configs/train.py:142` defaults to `steps: int = 100_000`. DP ran 30k, ACT ran 50k. Go to at least
100k for both; DP commonly wants 200k.

## Commands

```bash
# Diffusion — horizon 64 so T_a=32 is reachable, padding fixed, 4x the steps
lerobot-train \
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
  --steps=200000 \
  --policy.push_to_hub=true --policy.repo_id=loopwatt/slot_v2_diffusion_h64

# ACT — native chunk size, 2x the steps
lerobot-train \
  --dataset.repo_id=loopwatt/loopwatt_slot_v2_full \
  --policy.type=act \
  --policy.chunk_size=100 \
  --policy.n_action_steps=16 \
  --steps=100000 \
  --policy.push_to_hub=true --policy.repo_id=loopwatt/slot_v2_act_c100
```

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
