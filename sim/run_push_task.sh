#!/usr/bin/env bash
# Is delay intolerance about GRASP PRECISION? A non-prehensile task is the test.
#
# THE CLAIM THIS IS CHECKING. The project's load-bearing task statement is "the value of power
# tuning is set by the task's delay tolerance, which varies 8x across the tasks we measured"
# (spatial[0] loses 12 points per tick at the knee, object[0] loses 1.5). Right now that rests on
# two tasks plus a 10-task sweep in which 0 of 10 slopes resolved and 4 were NEGATIVE, so the IQR
# there is an upper bound and not an estimate. The statement is a correlation with n=2.
#
# WHY A PUSHING TASK TURNS IT INTO A MECHANISM. `libero_goal[5]`, "push the plate to the front of
# the stove", is the only NON-PREHENSILE task in the suites we have: no grasp, no instant where
# millimetre precision gates success, just quasi-static contact. If delay intolerance is really
# about the precision of the grasp, this curve should be markedly FLATTER than spatial[0]'s. That
# is a causal claim, not another sample, and it is the cheapest one available.
#
# T_a=20, not 10. That is the project's hardened operating point (-38% E_succ, n=100 paired,
# p=0.0070), so the sweep should characterise the task at the setting we would actually ship.
#
# n=50 PER CELL, not 20. The T_a hardening showed a 14-point gap going UNRESOLVED at n=50
# (p=0.1185) and only resolving when two seeds pooled to n=100. So n=20 cannot see anything this
# project cares about, and n=50 is the floor rather than a luxury. Read every "unresolved" below
# as "underpowered" unless the point estimates are also close.
#
# ------------------------------------------------------------------------------------------------
# PRE-STATED GATES.
#   G-1  THE TASK IS USABLE. d=2 lands in 40-95%. Below that there is no headroom to lose and the
#        slope is unmeasurable; above it the task is saturated and every delay looks free.
#   G-2  THE MECHANISM. Slope over d=4->8 in points of success per tick, against the two measured
#        references: spatial[0] -5.5 (grasping, hard) and object[0] -1.5 (grasping, easy). PASS if
#        the pushing task is FLATTER than spatial[0] by more than the n=50 noise band, which
#        supports "delay intolerance tracks grasp precision". FAIL (as steep or steeper) is the
#        more interesting result: it would mean precision is NOT the mechanism and the 8x spread
#        is something else, which must be found before the claim is written up.
#   G-3  DOES THE FLATNESS PAY? If the knee sits at d>=8, price the slowest state it admits against
#        the d=4 optimum. A flatter task is worth more to power tuning; quantify by how much rather
#        than asserting it.
# ------------------------------------------------------------------------------------------------
#
#   bash sim/run_push_task.sh
set -euo pipefail
cd "$(dirname "$0")"
OUT=${OUT:-results/push_task.csv}
SUITE=${SUITE:-libero_goal}
TASK=${TASK:-5}
EPISODES=${EPISODES:-50}
SEED=${SEED:-11000}
TA=${TA:-20}
DELAYS=${DELAYS:-"100 200 400 600"}
export LIBERO_CONFIG_PATH=.libero MUJOCO_GL=cgl PYTORCH_ENABLE_MPS_FALLBACK=1

# shellcheck disable=SC2086
for MS in $DELAYS; do
  echo
  echo "=== $SUITE[$TASK]  delay ${MS}ms (d=$((MS / 50)))  T_a=$TA  n=$EPISODES ==="
  .venv/bin/python libero_rollout.py --suite "$SUITE" --task-id "$TASK" \
    --k 1 --ta "$TA" --rtc guided --rtc-schedule ZEROS --async-delay "$MS" \
    --episodes "$EPISODES" --seed "$SEED" --out "$OUT"
done
echo
echo "done -> $OUT"
