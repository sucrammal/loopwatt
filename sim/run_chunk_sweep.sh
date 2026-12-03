#!/usr/bin/env bash
# Sweep the execution horizon T_a at fixed delay. The knob this project never swept.
#
# WHY T_a AND WHY NOW. Every success number in the project is at T_a=10. A coverage count over
# `sim/results/*.csv` finds 50-130 episodes per delay point at T_a=10 and only scattered n=10-20
# cells at T_a=4 and T_a=20, each tangled with a different delay -- so there is no clean sweep, and
# the one knob with three properties no hardware knob has is the one we never measured:
#
#   1. **It is the only knob that moves the idle/busy split.** A bigger horizon means fewer inference
#      calls per episode, so a longer idle gap per chunk. Idle is 49% of per-chunk energy at the
#      recommended operating point (`analysis/slack_value.py`), and no clock setting changes that
#      ratio. T_a does.
#   2. **Its staleness cost is larger than the delay's and we never priced it.** Mean staleness is
#      d + (T_a-1)/2. At T_a=10 that second term is +4.5 steps, LARGER than d=4 itself. The project
#      has spent its whole measurement budget on d while a bigger term sat next to it unmeasured.
#   3. **It is free to switch.** Changing T_a costs nothing -- no clock settling, none of the 441 ms
#      (clock) or 1359 ms (power mode) that killed per-phase hardware switching on the AGX.
#
# AND IT IS THE ONE KNOB THAT COULD STILL SUPPORT H1. The chunk deadline is L <= T_a*dt. A small
# horizon shortens the deadline and makes slow clocks infeasible; a large horizon removes the
# deadline and makes every clock in the plateau equivalent -- which is precisely the 1.0% decoupling
# gap P2 measured and could not explain. T_a is therefore the knob that decides whether the hardware
# coupling is switched ON AT ALL. If the energy-optimal power state moves with T_a, H1 has a
# claimable form; if it does not, independent tuning is sufficient and we say so and stop.
#
# ------------------------------------------------------------------------------------------------
# PRE-STATED GATES, written before the run.
#
#   G-a  T_a MATTERS AT ALL. At least one adjacent pair in the sweep is resolved by paired exact
#        McNemar at p < 0.05. If success is flat across the whole range, T_a is a free knob, the
#        largest horizon wins on energy outright, and that is the result -- do not then go hunting
#        for a delay at which it is not flat.
#   G-b  H1, IN THE RIGHT METRIC. The E_succ-optimal AGX power state differs across T_a. Composed
#        offline by `analysis/chunk_sweep.py` against the measured power table, so this gate costs no
#        extra sim time. PASS = joint (T_a, power-state) tuning has something to find.
#   G-c  IS STALENESS ONE NUMBER? The mean-staleness model says success at (d=4, T_a) should match
#        success at (d = 4 + (T_a-1)/2, T_a=10) -- i.e. that only the SUM matters and the two routes
#        to staleness are interchangeable. We have the T_a=10 curve at n=50 across d=2..14, so this
#        is directly checkable. PASS (within paired McNemar p > 0.05 at the comparable points) means
#        the whole accuracy surface collapses to one parameter, which is a much stronger claim than
#        either sweep alone. FAIL means d and T_a act through different mechanisms, which is also a
#        finding and a more interesting one.
# ------------------------------------------------------------------------------------------------
#
# WHY d=4 AND NOT d=0. d=4 (200 ms) is the recommended operating point and the knee of the measured
# success curve, so it is where a horizon change can plausibly tip the outcome either way. At d=0
# there is no staleness to trade against and T_a would only measure the deadline.
#
# WHAT WILL PROBABLY HAPPEN, SO THAT BEING WRONG IS INFORMATIVE. Predicted from mean staleness:
# T_a=2 -> 4.5 effective, T_a=5 -> 6, T_a=10 -> 8.5, T_a=20 -> 13.5, T_a=50 -> 28.5. Against the
# measured d-curve that predicts roughly 62%, 56%, 46%, 10% and 0%. If T_a=20 and T_a=50 do NOT
# collapse, the mean-staleness model is wrong and G-c fails -- which is the outcome worth having.
#
# SEED 4000. Fresh: 1000 and 2000 are spent on spatial delay sweeps, 3000 on the second task.
# `episode_index` picks the init state, so all five cells share the same 50 initial states and the
# paired tests in the gates are legitimate.
#
# THE SMALL-HORIZON CAVEAT. At T_a=2 the chunk period is 100 ms against an L of ~178 ms, so the
# policy stalls every chunk. Our evidence that stalling is nearly free comes from n=10 cells
# (`docs/libero_plan.md`), so the T_a=2 cell may be measuring the stall model rather than staleness.
# It is kept because that is itself worth knowing, and `--ta 5` is the fallback anchor if it is wild.
#
#   bash sim/run_chunk_sweep.sh
set -euo pipefail
cd "$(dirname "$0")"

OUT=${OUT:-results/chunk_sweep.csv}
SUITE=${SUITE:-libero_spatial}
TASK=${TASK:-0}
EPISODES=${EPISODES:-50}
SEED=${SEED:-4000}
DELAY=${DELAY:-200}          # d=4 at LIBERO's 20 Hz.
TAS=${TAS:-"2 5 10 20 50"}
export LIBERO_CONFIG_PATH=.libero MUJOCO_GL=cgl PYTORCH_ENABLE_MPS_FALLBACK=1

for TA in $TAS; do
  echo
  echo "=== $SUITE[$TASK]  T_a=$TA  delay=${DELAY}ms (d=$((DELAY / 50)))  "\
"mean staleness=$(awk -v d=$((DELAY / 50)) -v t="$TA" 'BEGIN{printf "%.1f", d + (t-1)/2}')  n=$EPISODES ==="
  .venv/bin/python libero_rollout.py \
    --suite "$SUITE" --task-id "$TASK" --episodes "$EPISODES" --seed "$SEED" --out "$OUT" \
    --k 1 --ta "$TA" --async-delay "$DELAY" --rtc guided --rtc-schedule ZEROS
done

echo
echo "=== gates ==="
cd ..
sim/.venv/bin/python analysis/chunk_sweep.py "sim/$OUT" || \
  echo "analysis/chunk_sweep.py failed; raw rows are in sim/$OUT"
