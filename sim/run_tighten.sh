#!/usr/bin/env bash
# Two trials that tighten existing results rather than testing anything new.
#
# CELL 1 -- IS GUIDANCE REALLY INERT AT d=0? (confirms the compression + GLUESTICK results)
# run_k_rtc_control.sh showed RTC guidance is worth +28 points at K=1, which raised the worry that
# the compression cliffs might be guidance artifacts rather than model properties -- every sparsity,
# quantization and GLUESTICK cell ran `--rtc guided`. Reading the code says the worry does not
# apply: compress_screen.csv and gluestick_sweep.csv both ran at **d=0**, where
# `predict_action_chunk(inference_delay=0)` pins zero committed actions and the ZEROS schedule
# guides nothing past them, so `window = prev[:, 0:T_a]` is just the fresh chunk -- structurally
# identical to plain chunking. But that is an argument from source, and this project has spent the
# day learning the difference between a number read and a number assumed. One cell settles it:
# dense at d=0 with guidance OFF, seed 6000, n=50, which pairs against compress_screen.csv's dense
# cell on the same initial states.
#   GATE: the two must agree within the n=50 band (|delta| < 14 points, and the paired test must
#   NOT resolve). PASS -> guidance is inert at d=0, and every compression conclusion stands as a
#   model property. FAIL -> guidance is active even with nothing committed, and the whole
#   compression screen must be re-run with it off before any cliff is reported.
#
# CELL 2-3 -- THE WEAK LEG OF THE DELAY-TOLERANCE CLAIM.
# The three-task claim is libero_object[0] 1.5, libero_spatial[0] 2.5, libero_goal[5] 11.5
# pts/tick. The outer two are n=50 and the pushing one resolves at p=0.0000, but **spatial[0]'s own
# 2.5 is n=20 from task_distribution.csv and does not resolve on its own (2-0, p=0.5000)**. It is
# also the reference the whole "grasp precision is not the mechanism" argument is graded against,
# and the apparent large-n cells at d=4 and d=8 elsewhere in the repo pool ACROSS TASKS
# (second_task.csv is object[0], task_distribution.csv is ten tasks), which is the same pooling
# error that produced the retracted +48.9% decoupling gap. So measure it properly: d=4 and d=8 on
# spatial[0], T_a=10 to match task_distribution's horizon, n=50, one seed, shared initial states.
#   GATE: the slope must land in [0.0, 5.0] pts/tick to keep spatial[0] on the grasper side of the
#   three-task spread. Above 9.0 and it joins the pushing task, which would collapse the spread the
#   H5 argument rests on and mean the mechanism story needs rewriting rather than tightening.
set -euo pipefail
cd "$(dirname "$0")"
EPISODES=${EPISODES:-50}
export LIBERO_CONFIG_PATH=.libero MUJOCO_GL=cgl PYTORCH_ENABLE_MPS_FALLBACK=1

echo "=== CELL 1: dense, d=0, T_a=10, RTC OFF, seed 6000 (pairs with compress_screen dense)"
.venv/bin/python libero_rollout.py --suite libero_spatial --task-id 0 \
  --k 1 --ta 10 --rtc off --async-delay 0 \
  --episodes "$EPISODES" --seed 6000 --out results/d0_rtcoff.csv

for MS in 200 400; do
  echo "=== spatial[0] delay ${MS}ms (d=$((MS / 50))), T_a=10, n=$EPISODES, seed 16000"
  .venv/bin/python libero_rollout.py --suite libero_spatial --task-id 0 \
    --k 1 --ta 10 --rtc guided --rtc-schedule ZEROS --async-delay "$MS" \
    --episodes "$EPISODES" --seed 16000 --out results/spatial_slope.csv
done
echo "done -> results/d0_rtcoff.csv results/spatial_slope.csv"
