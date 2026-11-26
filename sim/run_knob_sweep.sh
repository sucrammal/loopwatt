#!/usr/bin/env bash
# Rollout confirmation for the knob candidates that survived knob_screen.py.
#
# The screen is a latency measurement; this is the accuracy half, and it is ordered by how much
# each cell decides. Every cell is n=10, K and T_a fixed unless the cell varies them, seeded from
# 1000 so init states AND sampling noise are paired with results/staleness.csv -- which already
# supplies two of the cells we would otherwise have to run:
#
#   512/both d=0  ->  7/10        512/both d=2  ->  4/10        512/both d=7  ->  0/10
#
# Two routes are under test, and they are alternatives, not complements:
#
#   ROUTE A (cut L so d falls back under the staleness cliff). The screen says 128 px with one
#   camera runs at 83-90 ms, i.e. d=2, against 311 ms and d=7 for the checkpoint's own setting.
#   The control is the same resolution at d=0: if THAT fails, the resolution is simply out of
#   distribution and the latency win is worthless, so it runs first.
#
#   ROUTE B (tolerate d instead of cutting it). RTC conditions each chunk on the one it replaces.
#   Its cells sit at d=7, the real operating point, where plain chunking scores 0/10 -- so any
#   success at all is a win. K is swept inside RTC because guidance acts during integration: if
#   RTC makes K buy delay tolerance, K stops being degenerate, and that is the single most
#   valuable outcome available today.
#
# Serial on purpose. Parallel rollouts would contend for the GPU and corrupt every latency number
# in the file (see docs/libero_plan.md, "parallel rollouts cannot measure power").
set -euo pipefail
cd "$(dirname "$0")"

OUT=${OUT:-results/knob_rollouts.csv}
EPISODES=${EPISODES:-10}
SEED=${SEED:-1000}
export LIBERO_CONFIG_PATH=.libero MUJOCO_GL=cgl PYTORCH_ENABLE_MPS_FALLBACK=1

run() {
  echo "=== $* ==="
  .venv/bin/python libero_rollout.py --episodes "$EPISODES" --seed "$SEED" --out "$OUT" "$@"
}

# Route A: is low resolution accuracy-neutral (d=0), and does its latency win convert (d=2)?
run --k 1 --ta 10 --res 128 --cameras wrist     --async-delay 0
run --k 1 --ta 10 --res 128 --cameras wrist     --async-delay 83.5
run --k 1 --ta 10 --res 128 --cameras agentview --async-delay 0
run --k 1 --ta 10 --res 128 --cameras agentview --async-delay 90.1

# Route B: does RTC beat 0/10 at the real operating point, and does K matter under it?
run --k 1 --ta 10 --rtc guided --async-delay 350
run --k 5 --ta 10 --rtc guided --async-delay 350
run --k 5 --ta 10                --async-delay 350   # control for the K=5 RTC cell

# Route A, the milder resolution step, for the shape of the resolution/accuracy curve.
run --k 1 --ta 10 --res 256 --cameras both --async-delay 0
run --k 1 --ta 10 --res 256 --cameras both --async-delay 141.3

# Attribution. The feasible cells change resolution AND camera count at once, so a failure there
# does not say which did it. These two isolate one knob each, both at d=0 so the delay is out of
# the way: resolution alone at its strongest step, and the camera drop alone at full resolution.
run --k 1 --ta 10 --res 128 --cameras both      --async-delay 0
run --k 1 --ta 10            --cameras agentview --async-delay 0

echo "done -> $OUT"
