#!/usr/bin/env bash
# THE RUN H1 RESTS ON. d=2 vs d=4 at T_a=10, paired, n=50 each.
#
# WHY THIS IS NOW THE MOST IMPORTANT CELL IN THE PROJECT. `analysis/e_succ_frontier.py` shipped a
# hardcoded success-vs-delay table that reproduces from no committed CSV, and where a clean
# constant-delay comparison exists it is optimistic: it claimed 74% at d=4 against 110/170 = 65%
# measured, Wilson [57, 71]. That 9-point error made the d=2 and d=4 power states a near-tie
# (354 vs 356 J), and THAT TIE is where the project's "+0.4% decoupling gap" came from -- the
# number the 2026-12-09 checkpoint used to conclude H1 was real but negligible.
#
# On the measured curve the same two states are 317 vs 472 J, so the decoupling gap is +48.9%, and
# H1 -- the hypothesis the entire project is built on -- goes from "negligible" to "large". A
# reversal that big cannot ship on the arm it currently rests on: **d=2 at T_a=10 is 16/20, n=20**,
# the floor this project measured as too small to resolve anything. d=4 is well measured (n=170).
#
# So: both arms at n=50, ONE seed, SAME initial states, so the contrast is paired rather than
# pooled across files at different seeds the way the current comparison is.
#
# PRE-STATED GATES.
#   G-1  The d=2 arm must land in [70%, 90%]. The provisional curve says 80% and d=0 independently
#        says 78% (32/41), so this is a replication check on the arm that carries the result.
#   G-2  d=2 must beat d=4 by a margin that RESOLVES (exact McNemar p<0.05 on 50 paired episodes).
#        PASS -> the decoupling gap is real and H1 is supported at the project's own operating
#        point, which is the strongest positive result available and reverses the checkpoint.
#        FAIL -> per this project's calibration that is underpowered, not absent, but the honest
#        write-up then reports the gap as "between +0.5% and +49%, depending on a success curve we
#        cannot pin down", which is not publishable. In that case buy a second seed before claiming
#        anything about H1.
#   G-3  Sanity: if d=2 comes back BELOW d=4, something is wrong with the delay plumbing, not with
#        H1. Check `mean_staleness` and `chunk_d` in the CSV before interpreting.
set -euo pipefail
cd "$(dirname "$0")"
EPISODES=${EPISODES:-50}
SEED=${SEED:-13000}
export LIBERO_CONFIG_PATH=.libero MUJOCO_GL=cgl PYTORCH_ENABLE_MPS_FALLBACK=1
for MS in 100 200; do
  echo
  echo "=== libero_spatial[0] delay ${MS}ms (d=$((MS / 50))), T_a=10, n=$EPISODES, seed $SEED ==="
  .venv/bin/python libero_rollout.py --suite libero_spatial --task-id 0 \
    --k 1 --ta 10 --rtc guided --rtc-schedule ZEROS --async-delay "$MS" \
    --episodes "$EPISODES" --seed "$SEED" --out results/h1_confirm.csv
done
echo "done -> results/h1_confirm.csv"
