#!/usr/bin/env bash
# Record the handful of rollouts that SHOW a result, for the project website.
#
# WHY THESE SIX AND NOT A RANDOM SAMPLE. A generic successful rollout says nothing a reader cannot
# get from the LIBERO paper. Each pair below is the same TASK and the same INITIAL STATE -- the
# seed and episode index are held fixed, so `episode_index` selects the same scene and the only
# difference is the knob -- which is what makes the comparison legible as a result rather than as
# two unrelated clips.
#
#   1-3  COMPRESSION CLIFF, seed 6000 ep0 (d=0). dense SUCCEEDS; 2:4 sparsity and 4-bit both FAIL
#        from the identical start. This is the paper's Table 1 collapse reproduced on a 500M
#        policy, and it is the most legible failure we have: the pruned policy visibly flails.
#   4-5  THE PHASE LICENCE, seed 9000 ep0. `none` (d=2 throughout) and `retreat` (d=14 during
#        retreat) BOTH succeed and look the same. Looking the same IS the finding -- a 7x slower
#        clock over 22.9% of the episode is invisible, measured at 39/50 vs 39/50, p=1.0.
#     6  THE COUNTER-CASE, seed 9000 ep0. The same 7x slowdown during `reach` instead. Pair it
#        with 4-5 and the point lands without a plot: delay tolerance is a property of the PHASE,
#        not of the robot.
#
# Frames are what `frame_of` gives -- the exact pixels the policy was fed, both cameras side by
# side -- not a separate prettier render. If a clip looks wrong, the policy got wrong frames.
#
#   bash sim/record_videos.sh
set -euo pipefail
cd "$(dirname "$0")"
VD=${VD:-out/videos/website}
export LIBERO_CONFIG_PATH=.libero MUJOCO_GL=cgl PYTORCH_ENABLE_MPS_FALLBACK=1
mkdir -p "$VD"
R=".venv/bin/python libero_rollout.py --suite libero_spatial --task-id 0 --k 1 --ta 10 \
   --rtc guided --rtc-schedule ZEROS --episodes 1 --video-episodes 1 --video-dir $VD \
   --out results/website_videos.csv"

echo "=== 1/6 dense (expect OK) ==============================="
$R --seed 6000
echo "=== 2/6 2:4 sparsity (expect FAIL) ======================"
$R --seed 6000 --sparsity 2:4
echo "=== 3/6 4-bit weights (expect FAIL) ====================="
$R --seed 6000 --wbits 4
echo "=== 4/6 all-fast reference d=2 (expect OK) =============="
$R --seed 9000 --phase-hi none --d-lo 100 --d-hi 700
echo "=== 5/6 d=14 during RETREAT (expect OK -- free) ========="
$R --seed 9000 --phase-hi retreat --d-lo 100 --d-hi 700
echo "=== 6/6 d=14 during REACH (expect FAIL) ================="
$R --seed 9000 --phase-hi reach --d-lo 100 --d-hi 700
echo
echo "done -> $VD"
ls -la "$VD"
