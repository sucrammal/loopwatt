#!/usr/bin/env bash
# H5 v2 -- a PRE-REGISTERED test that separates two competing attributions.
#
# WHY v1 DID NOT TEST ANYTHING. run_constraint.sh gated the slope to [3.0, 9.0], a band 6.0
# wide. The bootstrap 95% CI on a paired d=4->8 slope at n=50 is 8.0 wide. The interval was
# wider than the gate, so no outcome could have passed and the "failure" carried no
# information. v1 also picked libero_goal[0], which runs at 16% at d=4 -- under its own G-1
# floor, so its flatness is a floor effect, not delay tolerance. Both are design faults, not
# results. H5 is UNTESTED, not refuted.
#
# THE FIX IS THE LEVER, NOT THE SAMPLE. Slope SE scales as 1/(delay lever) but only as
# 1/sqrt(n). Widening d=4->8 to d=2->12 is 2.5x tighter for free; buying that with episodes
# would cost 6.2x. At n=50 over a 10-tick lever the per-task slope SE is ~0.82 pts/tick,
# against ~2.04 in v1.
#
# WHAT MAKES THIS WORTH RUNNING: the two attributions predict OPPOSITE orderings on the same
# two tasks, so one run falsifies one of them.
#
#   precision (VLALagBench, Wen et al. 2026): delay tolerance tracks how precisely the task
#     must be positioned.  spatial[0] "pick up the black bowl BETWEEN the plate and the
#     ramekin" is tight  -> predicted STEEPEST.  goal[5] "push the plate to the front of the
#     stove" is loose    -> predicted FLATTEST.
#
#   constraint dimensionality (ours): delay tolerance tracks how many DOF the object retains.
#     Once grasped the object has 0 free DOF and rides out a stale action; in free contact it
#     has 6 and drifts.  goal[5] is non-prehensile -> predicted STEEPEST.  spatial[0] is
#     grasped -> predicted FLATTEST.
#
# PRE-REGISTERED, written before the run:
#   G-1 USABILITY. Every task must land in 60-90% at d=2. A task outside that band is dropped
#        and reported as dropped -- it cannot show a slope either way. This is what v1 missed.
#   G-2 THE DISCRIMINATING TEST. slope(goal[5]) - slope(spatial[0]), paired bootstrap, 95% CI.
#        CI entirely  > 0  -> supports constraint dimensionality, contradicts precision.
#        CI entirely  < 0  -> supports precision, refutes H5.
#        CI spans 0        -> UNRESOLVED at this n. Say so; do not read the sign.
#   G-3 ORDERING across all four tasks must be monotone in DOF (0 grasped < 1 articulated
#        < 6 free contact). A non-monotone ordering with non-overlapping CIs refutes the
#        mechanism even if G-2 passes, and that is the outcome we would report loudest.
#   G-4 SANITY. d=2 success must exceed d=12 success for every task. If not, the delay sweep
#        is not doing what we think and nothing else is interpretable.
#
# COST: 4 tasks x 3 delays x 50 episodes = 600 episodes, ~2.2 h. Shared initial states within
# a task, so every slope is paired.
set -euo pipefail
cd "$(dirname "$0")"
OUT=results/h5_v2.csv
SEED=18000
export LIBERO_CONFIG_PATH=.libero MUJOCO_GL=cgl PYTORCH_ENABLE_MPS_FALLBACK=1

# d = ceil(L/50 ms): 100 -> 2, 300 -> 6, 600 -> 12. The midpoint is there to catch a floor
# effect and to check the curve is monotone before any slope is believed.
for spec in "libero_spatial 0" "libero_object 0" "libero_goal 7" "libero_goal 5"; do
  set -- $spec
  for ms in 100 300 600; do
    echo "=== $1[$2]  delay ${ms}ms"
    .venv/bin/python libero_rollout.py \
      --suite "$1" --task-id "$2" --k 1 --ta 20 --rtc guided --rtc-schedule ZEROS \
      --async-delay "$ms" --episodes 50 --seed "$SEED" --out "$OUT"
  done
done
echo "done -> $OUT ; grade with: sim/.venv/bin/python analysis/h5_v2.py"
