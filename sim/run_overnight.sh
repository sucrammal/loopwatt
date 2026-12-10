#!/usr/bin/env bash
# Overnight queue on one Mac. One sweep at a time: two MPS jobs at once throttle each other and
# skew nothing useful except wall time (sim/README.md, "Screening a candidate knob").
#
#   0. renderer smoke test           (fails fast if offscreen rendering is broken)
#   1. reference check, 3 episodes   (libero_spatial[0], K=1, T_a=10, synchronous, seed 1000;
#                                     must match Marcus's paired run: success, fail, fail)
#   2. run_hw_sweep.sh               (d = 2,3,4,5 at n=50: every AGX state's sim cell)
#   3. run_boundary_sweep.sh         (d = 8,10,12,14 at n=50: where the staleness budget ends)
set -uo pipefail
cd "$(dirname "$0")"
export LIBERO_CONFIG_PATH=.libero MUJOCO_GL=cgl PYTORCH_ENABLE_MPS_FALLBACK=1
stamp() { date "+%Y-%m-%d %H:%M:%S"; }

echo "[$(stamp)] 0. smoke render"
.venv/bin/python smoke_render.py || { echo "smoke render failed"; exit 1; }

echo "[$(stamp)] 1. reference check"
.venv/bin/python libero_rollout.py --k 1 --ta 10 --episodes 3 --seed 1000 \
  --out results/refcheck_mikul.csv | tee out/refcheck.log
# Paired check: the same 3 init states and seeds in Marcus's results/staleness.csv (d=0, K=1,
# T_a=10, seed 1000) went success, fail, fail. A correct harness reproduces that pattern; a fixed
# success threshold does not work here, because those particular seeds are hard.
got=$(grep -E "^  ep [0-2] " out/refcheck.log | awk '{print ($3=="OK")?1:0}' | tr -d '\n')
if [ "$got" != "100" ]; then echo "[$(stamp)] reference check got $got, expected 100 -- stopping"; exit 1; fi

echo "[$(stamp)] 2. hw sweep"
./run_hw_sweep.sh || echo "[$(stamp)] hw sweep exited non-zero"

echo "[$(stamp)] 3. boundary sweep"
./run_boundary_sweep.sh || echo "[$(stamp)] boundary sweep exited non-zero"

echo "[$(stamp)] all done"
