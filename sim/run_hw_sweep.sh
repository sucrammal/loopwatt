#!/usr/bin/env bash
# HW sweep: the sim cells every measured AGX power state maps to, at n=50.
#
# sim/hw_table.py turns each Jetson power state into the delay it imposes at LIBERO's 20 Hz. For
# SmolVLA K=1 with the TensorRT action expert, the ten pinned AGX states land on only four delays:
#
#   d=2  MAXN_gpu1300, MAXN_gpu1300_emccap2133                        (L ~ 96-99 ms)
#   d=3  MAXN_gpu1020, MAXN_gpu816, MAXN_gpu612, MODE_50W_gpu816, emccap665   (105-146 ms)
#   d=4  MAXN_gpu408, MODE_50W_gpu408, MODE_50W_gpu612                (152-184 ms)
#   d=5  MAXN_gpu306                                                  (220 ms)
#
# (Stock PyTorch K=1 lands on d=3-5, so these four cells cover it too.)
#
# All four are under the d<=10 roof, so success should be flat across them. What is NOT known is
# whether it is flat enough: at n=10, MAXN_gpu1300 (d=2, 7/10) and MAXN_gpu306 (d=5, 6/10) give
# E_succ 127 J vs 142 J of compute, intervals [52, 317] and [61, 385] -- one episode decides it.
# The slow state draws 21% fewer watts, so it wins on E_succ unless success drops by more than
# ~21% between d=2 and d=5. That is the whole joint question for this policy on this board, and
# it needs n=50 per cell to answer.
#
# Prediction it could falsify: success at d=5 is within the d=2 Wilson interval at n=50, so the
# lowest-power state is also the lowest-E_succ state and the hardware choice decouples from the
# policy (H1's consequence refuted again, through staleness this time rather than the deadline).
#
# Paired design: same 50 init states and same seeds at every d. Aligned time base only
# (RtcPolicy, ZEROS schedule; at K=1 that is plain sampling executing chunk indices d..d+T_a-1).
# Then: python ../analysis/hw_energy_join.py results/*.csv --k 1 --ta 10
#
# Do not edit this script while it is running (bash reads it incrementally).
set -euo pipefail
cd "$(dirname "$0")"
OUT=${OUT:-results/hw_sweep.csv}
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
# d = 2, 3, 4, 5 at dt = 50 ms. The delay is set to exactly d*dt so ceil(L/dt) = d.
for MS in 100 150 200 250; do
  run --k 1 --ta 10 --rtc guided --rtc-schedule ZEROS --async-delay "$MS"
done
echo "done -> $OUT"
