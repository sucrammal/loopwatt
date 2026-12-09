#!/usr/bin/env bash
# The two cheap runs the checkpoint audit identified as worth buying. Queued behind run_multimodal.sh.
#
# CELL 1 -- THE ONLY B4 CELL THAT CHANGES A RECOMMENDATION. `analysis/b4_power_audit.py` graded every
# unresolved contrast in the repo and found exactly one whose resolution would change what we ship:
# d=2 vs d=0. The project's whole answer to "should we write a faster kernel?" is "no, because d=2
# already saturates accuracy" -- d=0 reads 78% (32/41) against d=2's 80-84%. But those two numbers
# come from different files at different seeds, so they are UNPAIRED and the comparison is the
# weakest kind in the repo. If d=0 is genuinely better than d=2, then sub-50 ms inference buys
# SUCCESS and the measured 3.1% ceiling on compute-side work is wrong. Pair it properly: d=0 at
# T_a=20, seed 11000, n=50, which matches the existing d=2 cell in push_task.csv's sibling config.
#
# CELLS 2-3 -- SEPARATE H5 FROM EPISODE LENGTH. The pushing task loses 11.5 pts/tick against 1.5-2.5
# for grasping tasks, which refuted "delay intolerance tracks grasp precision". The live confound is
# that the pushing task runs ~125 steps against spatial[0]'s ~80, so accumulated staleness over a
# longer episode could produce the slope by itself. `libero_10[3]`, "put the black bowl in the bottom
# drawer and close it", breaks the tie: episodes run ~360 steps (LONGER than the pushing task) but
# the object is GRASPED and held throughout. d=2 for this cell already exists in multimodal.csv
# (K=1, T_a=20, same seed), so only d=4 and d=8 are needed and they pair against it directly.
#
# GATE for H5, pre-stated and taken from docs/checkpoint_2026-12-09.md so it cannot be moved now:
#   slope <= 5.0 pts/tick  -> grasper-like despite the longest episodes in the project. Length is NOT
#                             the driver, and H5 (tolerance tracks continuous action/object coupling)
#                             survives as the live hypothesis.
#   slope >= 9.0 pts/tick  -> pushing-like. The slope tracks EPISODE LENGTH, H5 is refuted, and the
#                             replacement finding is better: delay tolerance is predictable from a
#                             quantity you can measure without running the policy.
#   between 5.0 and 9.0    -> undetermined. Report as such and claim NO mechanism.
set -euo pipefail
cd "$(dirname "$0")"
EPISODES=${EPISODES:-50}
export LIBERO_CONFIG_PATH=.libero MUJOCO_GL=cgl PYTORCH_ENABLE_MPS_FALLBACK=1

echo "=== CELL 1: libero_spatial[0] d=0 vs the existing d=2, T_a=20, n=$EPISODES"
.venv/bin/python libero_rollout.py --suite libero_spatial --task-id 0 \
  --k 1 --ta 20 --rtc guided --rtc-schedule ZEROS --async-delay 0 \
  --episodes "$EPISODES" --seed 11000 --out results/d0_pair.csv
echo "=== and its matched d=2 arm"
.venv/bin/python libero_rollout.py --suite libero_spatial --task-id 0 \
  --k 1 --ta 20 --rtc guided --rtc-schedule ZEROS --async-delay 100 \
  --episodes "$EPISODES" --seed 11000 --out results/d0_pair.csv

for MS in 200 400; do
  echo "=== H5: libero_10[3] delay ${MS}ms (d=$((MS / 50))), T_a=20, n=$EPISODES"
  .venv/bin/python libero_rollout.py --suite libero_10 --task-id 3 \
    --k 1 --ta 20 --rtc guided --rtc-schedule ZEROS --async-delay "$MS" \
    --episodes "$EPISODES" --seed 12000 --max-steps 600 --out results/h5_longgrasp.csv
done
echo "done -> results/d0_pair.csv results/h5_longgrasp.csv"
