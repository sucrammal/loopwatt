#!/usr/bin/env bash
# Sweep 3: re-measure the staleness curve with the chunk's TIME BASE ALIGNED.
#
# Sweep 2 produced a result that invalidates the premise of the staleness sweep. At d=7, RTC with
# `prefix_attention_schedule=ZEROS` scores 7/10 -- identical to the d=0 baseline -- at K=1, with
# L_med=313.8 ms (so d=7 is self-consistent) and E_act/success 316.5 J against the baseline's
# 291.3 J. Plain chunking at the same d is 0/10.
#
# ZEROS cannot be doing that through guidance, and the arithmetic says so. The schedule sets
# weights[:min(d, horizon)] = 1 and zero elsewhere, so the executed window (chunk indices d..d+Ta-1)
# gets weight zero. The correction is `grad(x1_t, x_t, grad_outputs=err)`, and because
# `x_t.requires_grad_(True)` is set only AFTER v_t is computed, dx1_t/dx_t is the identity and the
# correction equals err -- elementwise, zero wherever the weights are zero. At K=1 there is a single
# Euler step, so the network never sees a modified x_t either. **At K=1, ZEROS is mathematically
# identical to plain sampling on the executed window.**
#
# So the entire 0/10 -> 7/10 difference is the one other thing RtcPolicy does differently:
# it executes chunk indices d..d+Ta-1 instead of 0..Ta-1.
#
# That is a time-base question, not a policy question. Two async models:
#
#   A (QueuedPolicy): the action run at step s is chunk[i] from an observation (s-i-d) steps old.
#     The chunk's time base lags the wall clock by d. This is what you get by handing the policy a
#     stale observation and letting its queue run -- and it replays an action meant for d steps ago.
#   B (RtcPolicy): the action run at step s is chunk[d+j] from an observation (s-d-j) steps old.
#     The chunk's time base is aligned to the wall clock. This is what hardware does: the chunk
#     computed from obs(s) lands at s+d, so the action for s+d is index d.
#
# B is correct and A is not. results/staleness.csv measured A, so **the staleness cliff it reports
# is substantially an artifact of a mis-specified baseline**, and the real question -- where does
# the ALIGNED curve break? -- has never been asked. This sweep asks it.
#
# Cells 1-5 are the aligned re-run of results/staleness.csv at the same T_a=10 and the same seeds,
# so they pair against it cell for cell. T_a stays 10 even where d > T_a (stalls appear, exactly as
# in the original) so the comparison changes one thing only.
#
# Cells 6-7 are the two attribution cells that were lost when run_knob_sweep.sh was edited while
# bash was still reading it. Do not edit a running script.
set -euo pipefail
cd "$(dirname "$0")"

OUT=${OUT:-results/aligned_staleness.csv}
EPISODES=${EPISODES:-10}
SEED=${SEED:-1000}
export LIBERO_CONFIG_PATH=.libero MUJOCO_GL=cgl PYTORCH_ENABLE_MPS_FALLBACK=1

run() {
  echo "=== rollout $* ==="
  .venv/bin/python libero_rollout.py --episodes "$EPISODES" --seed "$SEED" --out "$OUT" "$@"
}

# 1-5. The aligned staleness curve. Plain (model A) scored 4/10 at d=2 and 0/10 at every d >= 5.
for MS in 100 250 500 700 1000; do
  run --k 1 --ta 10 --rtc guided --rtc-schedule ZEROS --async-delay "$MS"
done

# 6-7. The lost attribution cells: camera drop alone and resolution alone, both at d=0.
run --k 1 --ta 10 --cameras agentview --async-delay 0
run --k 1 --ta 10 --res 128 --cameras both --async-delay 0

echo "done -> $OUT"
