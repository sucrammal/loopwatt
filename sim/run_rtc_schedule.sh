#!/usr/bin/env bash
# The last knob: the RTC guidance SCHEDULE, tested where the policy actually works.
#
# WHY THIS IS THE BEST REMAINING CANDIDATE. run_k_rtc_control.sh measured that turning guidance off
# costs 28 points at K=1 (40% -> 68%, 6-20 paired, p=0.0094) while adding only 5 ms of latency
# (304.3 -> 309.7 ms). That is the only knob in this project with a large demonstrated range AND
# essentially no latency cost -- K costs 2.1x latency for nothing, sparsity and quantization are
# cliffs that save no energy, and the power states span only 2.1x in busy watts.
#
# AND IT HAS NEVER BEEN TESTED WHERE IT MATTERS. Across every CSV in the repo: rtc_sched is ZEROS in
# 3166 rows, LINEAR in 70, EXP in 10, and ONES in NONE. Every LINEAR and EXP cell ran at d=7, 14 or
# 20 -- deep in the region where ZEROS also scores 0/10 to 0/20. The same is true of the only
# off-default weights (3.0 and 30.0, both at d>=7, n=10). So the schedule comparison has only ever
# been made where the policy fails whatever you do, which is no comparison at all.
#
# WHAT THE SCHEDULE DOES. Inference takes time, so by the time a chunk is ready the arm has already
# executed d actions of the previous one. RTC generates the new chunk as an inpainting problem,
# holding what was committed. The schedule sets how hard the guidance weight falls off PAST those d
# actions: ZEROS pins only the committed ones and guides nothing else, ONES pins everything out to
# the horizon, LINEAR decays between.
#
# WHY H1 MIGHT LIVE HERE, with a mechanism rather than a hope. The number of committed actions IS d.
# At d=2 two actions are pinned out of a 20-step horizon and the rest is free; at d=4 it is four. So
# how much of the chunk the schedule should hold is a function of d by construction, and the optimal
# schedule has a real reason to MOVE with the delay. That is exactly H1's claim -- "the optimal
# setting differs with the operating point" -- in a knob that costs nothing to switch.
#
# DESIGN: schedule {ZEROS, ONES, LINEAR} x d {2, 4}, libero_spatial[0], K=1, T_a=20, n=50, one seed,
# shared initial states so every contrast is paired. ZEROS at both delays is the project default and
# the reference. d=2 and d=4 are both inside the working region (83% and 73% measured), which is the
# point -- unlike every previous schedule cell.
#
# PRE-STATED GATES.
#   G-1  IS ZEROS THE RIGHT DEFAULT? Any schedule beating ZEROS at a usable delay by a margin that
#        resolves (exact McNemar p<0.05, n=50 paired) is a free accuracy win, since the schedule
#        costs no latency. FAIL means ZEROS is vindicated and the project's default was right by
#        luck rather than by test.
#   G-2  DOES THE OPTIMUM MOVE WITH d? If the best schedule at d=2 differs from the best at d=4,
#        and at least one of those contrasts resolves, that is H1's coupling in a knob with a
#        28-point range and no latency cost -- the first support H1 would have on any axis. If the
#        same schedule wins at both, H1 stays dead and the knob is static.
#   G-3  SANITY: the schedule must not change latency. L_med should sit within a few ms across all
#        three at fixed d. If it does not, the schedule is buying accuracy with time and must be
#        priced in E_succ rather than treated as free.
set -euo pipefail
cd "$(dirname "$0")"
OUT=${OUT:-results/rtc_schedule.csv}
EPISODES=${EPISODES:-50}
SEED=${SEED:-15000}
export LIBERO_CONFIG_PATH=.libero MUJOCO_GL=cgl PYTORCH_ENABLE_MPS_FALLBACK=1
for MS in 100 200; do
  for SCHED in ZEROS ONES LINEAR; do
    echo
    echo "=== libero_spatial[0]  sched=$SCHED  delay ${MS}ms (d=$((MS / 50)))  K=1 T_a=20  n=$EPISODES ==="
    .venv/bin/python libero_rollout.py --suite libero_spatial --task-id 0 \
      --k 1 --ta 20 --rtc guided --rtc-schedule "$SCHED" --async-delay "$MS" \
      --episodes "$EPISODES" --seed "$SEED" --out "$OUT"
  done
done
echo
echo "done -> $OUT"
