#!/usr/bin/env bash
# B3, THE PROJECT'S LARGEST CAVEAT: is the delay-tolerance headline a task property or task choice?
#
# WHY. Nearly every number in this project comes from ONE task, libero_spatial[0]. The second-task
# run (sim/run_second_task.sh) showed why that matters: libero_object[0] scored 50/50, 50/50, 47/50,
# 13/50 at d = 2, 4, 8, 12 against spatial[0]'s 38/50, 37/50, 26/50, 11/50. **The SHAPE transports
# but the level and the knee do not** -- the knee is at d=8 on object and d=4 on spatial.
#
# And the quantity that decides whether power tuning pays is not the success LEVEL but the SLOPE of
# the success curve -- points of success lost per tick of added delay. (The project briefly claimed
# the 1/p factor in E_succ amplifies a misranking; that was wrong and is retracted in CLAUDE.md.
# The relative cost of losing a point of success is U-shaped with a minimum near p=0.70, so it is
# the slope, not the level, that does the work: spatial loses ~12 points/tick and costs +40.0% of
# E_succ, object loses ~1.5 points/tick and costs +5.3% -- 8x in slope, 7.5x in penalty.)
#
# So the open question is a DISTRIBUTION question: across tasks, how much does delay tolerance vary?
# If spatial[0] sits in the bulk, the headline is a measured property of the benchmark. If it is an
# outlier, the headline is task selection and must be reported as such.
#
# DESIGN. All ten libero_spatial tasks at d=4 and d=8, n=20, one seed, so each task's two cells are
# paired on initial state. d=4 and d=8 bracket spatial[0]'s knee, and 4 ticks of separation is wide
# enough that the per-task slope is not pure noise at n=20.
#
# -------------------------------------------------------------------------------------------------
# PRE-STATED GATES.
#
#   G-1  SPREAD. Report the interquartile range of per-task slope (points of success lost per tick,
#        d=4 -> d=8). This is the headline number and it is descriptive, not pass/fail.
#   G-2  IS TASK 0 TYPICAL? Its slope must fall inside the 10-task interquartile range. PASS means
#        the project's single-task results generalise in the one way that matters and B3 narrows to
#        a level caveat rather than a slope caveat. FAIL means every operating-point claim in the
#        project is conditioned on an atypical task and must say so in the same sentence.
#   G-3  SIGN. Count tasks whose slope is resolved at paired exact McNemar p < 0.05. If most tasks
#        are unresolved at n=20 the spread in G-1 is mostly sampling noise and the IQR is an upper
#        bound on the true spread, not an estimate of it.
# -------------------------------------------------------------------------------------------------
#
# SEED 8000. Fresh: 1000/2000 spatial delay, 3000 second task, 4000 chunk, 5000 staleness split,
# 6000 compression screen, 7000 gluestick, 9000 the 2:4 smoke test.
#
# COST. 20 cells x 20 episodes = 400 episodes. Failures run the full 280 steps, so budget 2.0-2.5 h.
# This is the longest run left; it is queued last on purpose.
#
#   bash sim/run_task_distribution.sh
set -euo pipefail
cd "$(dirname "$0")"

OUT=${OUT:-results/task_distribution.csv}
SUITE=${SUITE:-libero_spatial}
EPISODES=${EPISODES:-20}
SEED=${SEED:-8000}
DELAYS=${DELAYS:-"200 400"}
TASKS=${TASKS:-"0 1 2 3 4 5 6 7 8 9"}
export LIBERO_CONFIG_PATH=.libero MUJOCO_GL=cgl PYTORCH_ENABLE_MPS_FALLBACK=1

for t in $TASKS; do
  for ms in $DELAYS; do
    echo
    echo "=== $SUITE[$t]  d=$((ms / 50)) (${ms}ms)  K=1  T_a=10  n=$EPISODES ==="
    .venv/bin/python libero_rollout.py \
      --suite "$SUITE" --task-id "$t" --episodes "$EPISODES" --seed "$SEED" --out "$OUT" \
      --k 1 --ta 10 --async-delay "$ms" --rtc guided --rtc-schedule ZEROS
  done
done

echo
echo "=== gates ==="
cd ..
sim/.venv/bin/python analysis/task_distribution.py "sim/$OUT" || \
  echo "analysis/task_distribution.py failed; raw rows are in sim/$OUT"
