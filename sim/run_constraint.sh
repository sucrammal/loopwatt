#!/usr/bin/env bash
# H5, sharpened into a FALSIFIABLE PREDICTION: delay tolerance tracks the CONSTRAINT
# DIMENSIONALITY of the manipulated object, not the precision the task demands.
#
# WHY THIS IS THE NOVELTY PLAY. Wen et al. (VLALagBench, 2026) already report that latency
# sensitivity varies by task and attribute it to "task-specific requirements for precision and
# continuous motion". Our data CONTRADICTS the precision half of that attribution:
#
#   libero_spatial[0]  "pick up the black bowl BETWEEN the plate and the ramekin"   5.5 pts/tick
#   libero_goal[5]     "push the plate to the front of the stove"                  11.5 pts/tick
#
# The task with the LOOSEST precision requirement -- shoving a plate across a counter -- is 6.0
# pts/tick STEEPER than one that must thread a gripper between two obstacles. So precision is not
# the mechanism. What differs is how the object is CONSTRAINED while being manipulated.
#
# THE MECHANISM, stated so it can be wrong. Rank tasks by how many degrees of freedom the object
# retains while the policy acts on it:
#
#   GRASPED        0 DOF relative to the gripper. Rigidly attached: action error moves the object
#                  but cannot lose it. Re-acquisition is never needed.   -> FLATTEST
#   ARTICULATED    1 DOF, fixed by a hinge or slider. Contact CAN be lost, but the object cannot
#                  drift: it stays on its constraint manifold and can be re-contacted where it
#                  was left.                                             -> INTERMEDIATE
#   FREE CONTACT   6 DOF, coupled only through intermittent contact. Error accumulates in the
#                  object's pose with no constraint to re-find it against. -> STEEPEST
#
# This is a property you can read off the task DESCRIPTION before running anything, which is what
# makes it a prediction rather than a post-hoc fit of four points.
#
# THE PRE-REGISTERED PREDICTION. Written before the run; LIBERO's only free-push task is already
# measured at 11.5 and the grasping band is 1.5-5.5, so the articulated tasks must land BETWEEN:
#
#   PREDICT  libero_goal[0] "open the middle drawer of the cabinet"  slope in [3.0, 9.0]
#   PREDICT  libero_goal[7] "turn on the stove"                      slope in [3.0, 9.0]
#
# THREE WAYS THIS CAN FAIL, all informative:
#   (a) slope >= 11.0 on either -- as steep as free pushing. Then the mechanism is just "not
#       grasped" and constraint dimensionality adds nothing. H5 collapses to prehensile vs not,
#       which is a weaker claim we would have to report instead.
#   (b) slope <= 2.5 on either -- as flat as grasping. Then losing contact per se is not the
#       issue either, and the mechanism needs rebuilding from scratch.
#   (c) the two articulated tasks disagree with each other by more than the n=50 band. Then
#       "articulated" is not a category and the three-level story is wrong.
#
# CONFIGURATION, matched to libero_goal[5] exactly so the comparison is apples-to-apples:
# K=1, T_a=20, --rtc guided --rtc-schedule ZEROS, d=4 and d=8, n=50, one seed, shared states.
# NOTE a confound this does NOT fix: the existing four-task spread mixes horizons (goal[5] and
# libero_10[3] at T_a=20, spatial[0] and object[0] at T_a=10). These two cells match goal[5], so
# the articulated-vs-free-push comparison is clean; the grasping band is not.
#
# GATE ON USABILITY, checked before any slope is read: d=4 must land in 40-95% or the task has no
# room to lose and its slope means nothing.
set -euo pipefail
cd "$(dirname "$0")"
OUT=${OUT:-results/constraint.csv}
EPISODES=${EPISODES:-50}
SEED=${SEED:-17000}
export LIBERO_CONFIG_PATH=.libero MUJOCO_GL=cgl PYTORCH_ENABLE_MPS_FALLBACK=1
for TID in 0 7; do
  for MS in 200 400; do
    echo
    echo "=== libero_goal[$TID] (ARTICULATED)  delay ${MS}ms (d=$((MS / 50)))  K=1 T_a=20  n=$EPISODES ==="
    .venv/bin/python libero_rollout.py --suite libero_goal --task-id "$TID" \
      --k 1 --ta 20 --rtc guided --rtc-schedule ZEROS --async-delay "$MS" \
      --episodes "$EPISODES" --seed "$SEED" --out "$OUT"
  done
done
echo "done -> $OUT"
