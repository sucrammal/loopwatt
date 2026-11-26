#!/usr/bin/env bash
# Sweep 4: is the constraint the DEADLINE (d <= T_a) or STALENESS (d itself)?
#
# The aligned curve from sweep 3 (results/aligned_staleness.csv, T_a=10 throughout):
#
#   d     0     2     5     7    10    14    20
#   ---  ----  ----  ----  ----  ----  ----  ----
#   aligned    7/10  7/10  6/10  7/10  6/10  0/10  0/10
#   naive      7/10  4/10  0/10  0/10  0/10  0/10  0/10
#
# Flat at 6-7/10 all the way to d=10, then straight to zero at d=14. The collapse lands exactly
# where d crosses T_a=10 and `stall_per_chunk = max(0, d - T_a)` turns positive -- at d=14 the arm
# holds 4 steps per chunk and the episode runs 392 steps instead of 280.
#
# So there are two candidate constraints and sweep 3 cannot separate them, because d and (d - T_a)
# crossed zero together:
#
#   DEADLINE:  success needs d <= T_a. The pipeline must deliver a chunk inside the execution
#              window; staleness itself is nearly free. This is the chunk deadline L <= T_a * dt
#              that the hardware grid already behaves as if it has -- `L > T_a * 33.3 ms` predicted
#              stalls on 96/96 Orin Nano cells with zero disagreements -- and it binds by
#              EXCLUDING configurations, not by degrading them.
#   STALENESS: success degrades with d once d passes ~10 steps (500 ms), independent of T_a.
#
# They make opposite predictions, so three cells settle it:
#
#   1. d=14, T_a=20  -- high staleness, NO stalls. Deadline says pass, staleness says fail.
#   2. d=20, T_a=20  -- higher staleness, no stalls, at the chunk_size limit (d + T_a <= 50).
#   3. d=5,  T_a=4   -- LOW staleness, but d > T_a so stalls. Deadline says fail, staleness says
#                       pass. This is the sharper of the three because it runs the comparison
#                       backwards.
#
# If the deadline wins, LoopWatt's feasible set is {(K, T_a, S) : ceil(L(K,S)/dt) <= T_a} with
# success flat inside it, and the controller's job is to minimise energy subject to a hard
# feasibility constraint that couples the algorithmic knob T_a to the power state through L. That
# is a cleaner problem than the smooth accuracy/energy trade we have been looking for, and it is
# the one the hardware data already supports.
set -euo pipefail
cd "$(dirname "$0")"

OUT=${OUT:-results/deadline_vs_staleness.csv}
EPISODES=${EPISODES:-10}
SEED=${SEED:-1000}
export LIBERO_CONFIG_PATH=.libero MUJOCO_GL=cgl PYTORCH_ENABLE_MPS_FALLBACK=1

run() {
  echo "=== rollout $* ==="
  .venv/bin/python libero_rollout.py --episodes "$EPISODES" --seed "$SEED" --out "$OUT" \
    --rtc guided --rtc-schedule ZEROS "$@"
}

run --k 1 --ta 20 --async-delay 700    # d=14, T_a=20: staleness without stalls
run --k 1 --ta 4  --async-delay 250    # d=5,  T_a=4:  stalls without much staleness
run --k 1 --ta 20 --async-delay 1000   # d=20, T_a=20: at the d + T_a <= 50 limit
run --k 1 --ta 4  --async-delay 100    # d=2,  T_a=4:  feasible control for the T_a=4 row

echo "done -> $OUT"
