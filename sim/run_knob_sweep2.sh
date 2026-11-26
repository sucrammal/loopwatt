#!/usr/bin/env bash
# Second knob sweep: the free knobs left over after the first one, ordered by decisiveness.
#
# What the first sweep settled: resolution is dead (128 px scored 0/10 at d=0, with the delay
# removed, so the loss is accuracy and not staleness), and RTC is the only thing that has scored
# above zero past the staleness cliff.
#
# 1. THE HONESTY CELL, first because it can retract the headline. Every cell in sweep 1 was run at
#    an imposed d=7 so the comparison against the measured 0/10 baseline was paired. But K=5 under
#    RTC guidance actually measures L ~ 970 ms, which is d=19, not d=7. So "RTC at K=5 beats RTC at
#    K=1" is established at EQUAL d and not at each configuration's own operating point. This runs
#    K=5 at the d it really pays. If the gain disappears, the K-comes-back-under-delay claim dies
#    and we say so.
#
# 2. THE DEPTH KNOB, the largest untested lever available without training. Truncating the VLM and
#    the action expert to their first N layers is early exit without the multi-exit training that
#    DeeR-VLA (arXiv 2411.02359) needs. It is the only knob found so far that scales BOTH the
#    prefix and the per-step expert cost. The screen measures L(depth) with no rollouts; the
#    rollouts then run at d=0, because -- as resolution taught us -- a latency knob that destroys
#    accuracy with the delay removed is worthless whatever it does to d.
#
# 3. THE CAMERA KNOB AT NATIVE RESOLUTION. Sweep 1 only tested camera subsets at 128 px, which
#    changed two things at once. At 512 px the camera drop alone cuts the prefix 282 -> 157 ms
#    (43%) and keeps the vision encoder on the resolution it was trained at, so it is much less
#    out of distribution than 128 px was. This is the live remnant of Route A.
#
# 4. RTC'S OWN KNOBS, free and never swept. `schedule=ZEROS` is the sharpest of them: it holds the
#    d committed actions and guides nothing else, which separates "the hard prefix is what helps"
#    from "the soft continuity guidance is what helps". `--rtc-weight 30` asks whether more
#    continuity pressure is better. T_a=20 moves the execution horizon the guidance is built over.
#
# Serial on purpose: parallel rollouts contend for the GPU and corrupt every latency number.
set -euo pipefail
cd "$(dirname "$0")"

OUT=${OUT:-results/knob_rollouts2.csv}
SCREEN=${SCREEN:-results/depth_screen.csv}
EPISODES=${EPISODES:-10}
SEED=${SEED:-1000}
export LIBERO_CONFIG_PATH=.libero MUJOCO_GL=cgl PYTORCH_ENABLE_MPS_FALLBACK=1

run() {
  echo "=== rollout $* ==="
  .venv/bin/python libero_rollout.py --episodes "$EPISODES" --seed "$SEED" --out "$OUT" "$@"
}

# 1. Is the RTC K=5 result real at its own operating point? L~970 ms -> d=19.
run --k 5 --ta 10 --rtc guided --async-delay 970

# 2. Depth. Latency first, with no rollouts: one invocation per depth, because the screen's
#    deviation reference is per-run and so cannot compare depths -- latency is what we want here
#    and the d=0 rollout is the accuracy test.
for N in 16 12 8 4; do
  echo "=== screen vlm-layers=$N ==="
  .venv/bin/python knob_screen.py --res 512 --cameras both --rounds 4 --samples 2 \
    --vlm-layers "$N" --out "$SCREEN"
done
run --k 1 --ta 10 --vlm-layers 12 --async-delay 0
run --k 1 --ta 10 --vlm-layers 8  --async-delay 0

# 3. The camera knob at the resolution the encoder was trained at.
run --k 1 --ta 10 --cameras wrist     --async-delay 0
run --k 1 --ta 10 --cameras agentview --async-delay 192.6

# 4. RTC's internals, all at the cell that works (d=7, K=1, 2/10 in sweep 1).
run --k 1 --ta 10 --rtc guided --rtc-schedule ZEROS --async-delay 350
run --k 1 --ta 10 --rtc guided --rtc-weight 30      --async-delay 350
run --k 1 --ta 20 --rtc guided                      --async-delay 350

echo "done -> $OUT and $SCREEN"
