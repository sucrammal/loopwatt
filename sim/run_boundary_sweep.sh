#!/usr/bin/env bash
# Boundary sweep: where does the aligned staleness curve actually break? (checkpoint_2026-11-30, step 3)
#
# At n=10 the aligned curve is 6/10 at d=10 and 0/10 at d=14, so the budget is known only to a
# factor of 1.4 (500-700 ms). That matters for hardware in two places:
#   - stock-PyTorch SmolVLA at K=10 lands on d=12-18 across the AGX states (sim/hw_table.py), so
#     whether d=12 is alive decides whether any of those states is usable at all;
#   - any new knob that slows inference to save watts (cores off, CPU clock, 15W mode) spends this
#     budget, so the budget is the thing Shawn's knobs are measured against.
#
# Gate: locate the d where success crosses 50% to within +-2 steps. Cells at d = 8, 10, 12, 14,
# n=50 each, same init states and seeds as every other cell (paired).
#
# Do not edit this script while it is running (bash reads it incrementally).
set -euo pipefail
cd "$(dirname "$0")"
OUT=${OUT:-results/boundary_sweep.csv}
EPISODES=${EPISODES:-50}
SEED=${SEED:-1000}
DEVICE=${DEVICE:-mps}
export LIBERO_CONFIG_PATH=.libero PYTORCH_ENABLE_MPS_FALLBACK=1
[ "$DEVICE" = "mps" ] && export MUJOCO_GL=cgl || export MUJOCO_GL=${MUJOCO_GL:-egl}
run() {
  echo "=== rollout $* ==="
  .venv/bin/python libero_rollout.py --device "$DEVICE" --episodes "$EPISODES" --seed "$SEED" \
    --out "$OUT" "$@"
}
for MS in 400 500 600 700; do
  run --k 1 --ta 10 --rtc guided --rtc-schedule ZEROS --async-delay "$MS"
done
echo "done -> $OUT"
