#!/usr/bin/env bash
# Is the staleness budget PHASE-DEPENDENT? This is H1's phase clause, tested directly.
#
# Everything measured so far is a single scalar budget for a whole episode: aligned success is flat
# to d=10 and zero at d=14. But the method's actual claim is that the tolerable delay DIFFERS BY
# PHASE -- that reach can coast and the precision phase cannot. If that holds, a phase-aware
# controller has something to do even though no uniform knob trades accuracy for compute. If it is
# flat, the phase-aware half of the thesis is dead and we should know before writing it up.
#
# Design: a delay that is known-fatal when applied uniformly (d=14, 700 ms -> 0/10) is injected
# during ONE phase at a time, with the known-good d=2 (100 ms -> 9/10) everywhere else. A phase
# whose cell stays near 9/10 tolerates delay; one that collapses toward 0/10 is delay-critical.
# `none` and `all` are the uniform controls and must reproduce 9/10 and 0/10.
#
# VALIDITY CHECK, and it is not optional. The delay only changes where a chunk is LAUNCHED, and the
# phases are short: measured occupancy on successful episodes is reach 41-46 steps, grasp 9-12,
# transport 4-7, place 17-19. At T_a=10 that is ~4 chunks of reach and ~2 of place, but often ZERO
# of transport. Every row records `chunk_d`, the count of chunks launched at each delay, so a cell
# that never actually applied the high delay is visible instead of passing as a null result. A
# first version of this experiment silently applied nothing at all, because the phase labeller
# returned "reach" for all 280 steps -- see the three bugs fixed in phases.py.
#
# reach and place are the cells with the statistical power. transport and grasp are ~1 chunk each
# and are run for completeness, not for a verdict.
set -euo pipefail
cd "$(dirname "$0")"
OUT=${OUT:-results/phase_delay.csv}
EPISODES=${EPISODES:-10}
SEED=${SEED:-1000}
# `retreat` and `release` were missing from the original list by omission, not by design.
PHASE_LIST=${PHASE_LIST:-"none all reach place grasp transport"}
export LIBERO_CONFIG_PATH=.libero MUJOCO_GL=cgl PYTORCH_ENABLE_MPS_FALLBACK=1
# shellcheck disable=SC2086
for PH in $PHASE_LIST; do
  echo "=== phase-hi=$PH ==="
  .venv/bin/python libero_rollout.py --k 1 --ta 10 --rtc guided --rtc-schedule ZEROS \
    --phase-hi "$PH" --d-lo 100 --d-hi 700 --episodes "$EPISODES" --seed "$SEED" --out "$OUT"
done
echo "done -> $OUT"
