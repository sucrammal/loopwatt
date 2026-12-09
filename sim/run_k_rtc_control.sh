#!/usr/bin/env bash
# Is "K=1 beats K=10" a property of the POLICY, or a bug in OUR real-time chunking?
#
# WHAT PROVOKED THIS. multimodal.csv, libero_10[8], T_a=20, d=2, n=50 paired: K=1 scores 34/50 (68%)
# and K=10 scores 17/50 (34%) -- 19-2 discordant, p=0.0002. K=10 is 34 POINTS WORSE, resolved.
# Two facts make that more than a curiosity:
#   1. The checkpoint SHIPS num_steps=10. Our harness defaults to --k 1, so the whole project has
#      run off the designed configuration, and the designed configuration is the one that loses.
#   2. It replicates: CLAUDE.md already recorded "K=1 is cheapest *and* best" on libero_spatial[0].
#      So this is not an artifact of one task.
# Verified before writing this: the flag reaches the sampler (L_med 309.8 ms at K=1 -> 784.3 ms at
# K=10, 2.5x) and no episode terminates early (every failure sits at max_steps=602, successes ~380).
#
# THE CONFOUND THIS RUN REMOVES. Every cell above ran `--rtc guided`, which is inference-time
# Jacobian guidance applied to each chunk against the one it replaces. That guidance is OUR code,
# not the checkpoint's, and nothing has ever checked that it behaves correctly across step counts.
# If guidance is tuned, implicitly, for a single integration step, then running ten steps under it
# could degrade the sample regardless of what the policy can do unguided. In that case the finding
# is "our RTC breaks multi-step sampling" -- a bug in the harness that touches every K result in the
# project -- and NOT "the policy prefers one step".
#
# So: the same contrast with RTC OFF. `--rtc off` is the harness default and runs the checkpoint's
# own sampler with no guidance, which is the clean reference.
#
# PRE-STATED GATES.
#   G-1  If K=1 still beats K=10 by a margin that resolves, the effect SURVIVES without guidance.
#        The checkpoint is effectively a one-step model and multi-step sampling hurts it -- a real
#        finding about this distilled flow policy, and the project's K=1 choice is vindicated rather
#        than accidental.
#   G-2  If the gap COLLAPSES with RTC off (K=10 within the n=50 band of K=1, or ahead), then our
#        guided RTC degrades multi-step sampling and the 34-point gap is OUR BUG. Every K result in
#        the repo was measured under that bug and must be re-read; the K=1 operating point would
#        still be defensible on latency, but not on accuracy.
#   G-3  Sanity: L_med must still scale with K here (~310 -> ~780 ms). If it does not, the flag is
#        not reaching the sampler on this path and neither gate means anything.
set -euo pipefail
cd "$(dirname "$0")"
EPISODES=${EPISODES:-50}
SEED=${SEED:-12000}
export LIBERO_CONFIG_PATH=.libero MUJOCO_GL=cgl PYTORCH_ENABLE_MPS_FALLBACK=1
for K in 1 10; do
  echo
  echo "=== libero_10[8]  K=$K  T_a=20  RTC OFF  d=2  n=$EPISODES ==="
  .venv/bin/python libero_rollout.py --suite libero_10 --task-id 8 \
    --k "$K" --ta 20 --rtc off --async-delay 100 \
    --episodes "$EPISODES" --seed "$SEED" --max-steps 600 --out results/k_rtc_control.csv
done
echo "done -> results/k_rtc_control.csv"
