#!/usr/bin/env bash
# Do the dead knobs come alive on a task with the structure they need?
#
# K AND T_a ARE BOTH DEGENERATE ON `libero_spatial[0]`, AND FOR DIFFERENT REASONS.
#   K: all cost, no benefit. Latency scales 304.6 -> 641.1 ms from K=1 to K=10 (2.1x, analysis/
#      libero_gate.py), while success does NOT separate -- K=1 90% vs K=10 70% at n=10, p=0.6250,
#      with K=1 nominally AHEAD. A knob that buys latency and returns nothing is not a knob.
#   T_a: works, but in one direction only. T_a=20 beats T_a=10 (-38% E_succ, p=0.0070, n=100), and
#      nothing in the project explains WHY more open-loop commitment helps.
#
# THE TASK PROPERTY EACH ONE NEEDS.
#   K is the number of flow-matching integration steps. Fewer steps hurt only when the action
#   distribution is MULTIMODAL: a short sampler averages the modes and commands the mean, which for
#   two valid targets is the gap between them. `analysis/demo_branching.py` found 0 of 50 branching
#   DEMOS on LIBERO, but that tested the teleoperator, not the policy's uncertainty at inference.
#   `libero_10[8]`, "put both moka pots on the stove", has TWO IDENTICAL INTERCHANGEABLE objects, so
#   "pick up a moka pot" has two equally correct answers whether or not the human exploited it.
#   T_a commits to n_action_steps before re-observing. A HARD SUBGOAL BOUNDARY should punish that:
#   across release -> reach-the-second-object the correct action changes discretely, and 20 committed
#   actions must straddle it. `libero_10[8]` has exactly one such boundary.
#
# DESIGN: 2x2 on libero_10[8] (K in {1,10} x T_a in {10,20}) plus a SYMMETRY CONTROL.
#   The control is `libero_10[3]`, "put the black bowl in the bottom drawer of the cabinet and close
#   it": also long-horizon, also multi-stage, but ONE object and no interchangeable targets. It holds
#   episode length and task difficulty roughly fixed while removing the symmetry, which is what
#   isolates mode-averaging from "long tasks are just harder".
#
# DELAY IS PINNED AT d=2 IN EVERY CELL, DELIBERATELY, AND THIS IS A COUNTERFACTUAL.
#   K=10 really costs 641 ms, which at 20 Hz is d=13 and would fail on staleness alone. Pinning
#   --async-delay 100 asks "if K were free, would it buy accuracy?" -- isolating K's ACCURACY term
#   from its LATENCY term so the two can be priced separately. A K=10 win here is NOT a shippable
#   win; it is a licence to then pay 2.1x latency for it, which analysis/push_task.py-style E_succ
#   pricing would have to clear afterwards. Do not report a cell from this file as an energy result.
#
# ------------------------------------------------------------------------------------------------
# PRE-STATED GATES.
#   G-1  IS K ALIVE ANYWHERE? On libero_10[8] at matched T_a, K=10 must beat K=1 by a margin that
#        resolves (exact McNemar p<0.05 on 50 paired episodes). FAIL means K is dead even on the
#        task built to suit it, and the project should stop treating K as a knob and say so.
#   G-2  IS IT THE SYMMETRY? The K effect on libero_10[8] (two identical targets) must EXCEED the K
#        effect on libero_10[3] (one object) by more than the n=50 noise band. If both tasks move
#        together, the driver is episode length or difficulty, not mode-averaging, and G-1's win
#        would be mislabelled.
#   G-3  DOES THE T_a OPTIMUM MOVE WITH TASK STRUCTURE? On libero_spatial[0], T_a=20 beats T_a=10
#        (resolved, n=100). If that REVERSES here -- T_a=10 ahead on a task with a hard subgoal
#        boundary -- then the optimal horizon is task-dependent, which is H1's claim ("the optimal
#        (K, T_a, S) differs") in the one knob with a 38% effect. A reversal that resolves is the
#        most valuable outcome available from this run.
#   G-4  INTERACTION. If K matters only at the long horizon, the mechanism is not mode-averaging at
#        the grasp but error accumulated over a long commitment, which is a different finding and
#        must not be reported as the first.
# ------------------------------------------------------------------------------------------------
#
#   bash sim/run_multimodal.sh
set -euo pipefail
cd "$(dirname "$0")"
OUT=${OUT:-results/multimodal.csv}
EPISODES=${EPISODES:-50}
SEED=${SEED:-12000}
MAXSTEPS=${MAXSTEPS:-600}
export LIBERO_CONFIG_PATH=.libero MUJOCO_GL=cgl PYTORCH_ENABLE_MPS_FALLBACK=1

run() {  # task k ta
  echo
  echo "=== libero_10[$1]  K=$2  T_a=$3  d=2  n=$EPISODES ==="
  .venv/bin/python libero_rollout.py --suite libero_10 --task-id "$1" \
    --k "$2" --ta "$3" --rtc guided --rtc-schedule ZEROS --async-delay 100 \
    --episodes "$EPISODES" --seed "$SEED" --max-steps "$MAXSTEPS" --out "$OUT"
}

# 2x2 on the symmetric task
run 8 1 20
run 8 10 20
run 8 1 10
run 8 10 10
# symmetry control: one object, same horizon
run 3 1 20
run 3 10 20
echo
echo "done -> $OUT"
