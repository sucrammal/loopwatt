#!/bin/bash
# SmolVLA power-state sweep on the Orin Nano Super. Nano counterpart of lw_vla_sweep.sh.
#
# WHY THIS EXISTS. results/smolvla_feasibility.csv is AGX-only, so sim/hw_table.py says
# "smolvla is AGX only for now" and every Nano claim we have is Diffusion Policy. That leaves
# the Nano out of the one accounting the project is actually about. This measures the same
# grid on the Nano so E_succ can be composed for it.
#
# THREE DIFFERENCES FROM THE AGX SWEEP.
#   1. Rails. The Nano exposes VDD_IN (whole module), VDD_SOC and VDD_CPU_GPU_CV -- ONE rail
#      carrying CPU and GPU together. There is no AGX_MODULE equivalent and no way to split
#      compute from the rest. Cross-board watt comparisons are therefore invalid; only
#      within-board ratios transfer. See docs/checkpoint_2026-11-18.md.
#   2. Mode is fixed per boot. Once CUDA has run, an nvpmodel change needs a reboot, so the
#      mode is set ONCE here before any CUDA and only the GPU clock is swept after that.
#   3. Replicates. The AGX grid is one run per cell, which is why none of it carries an
#      interval. This runs REPS per cell so the Nano grid has a replicate floor.
#
# No EMC sweep: the Nano has no EMC devfreq node and no nvpmodel_clk_cap/emc.
#
#   bash jetson/lw_vla_sweep_nano.sh            # ~90 min at REPS=3
set -uo pipefail
cd "$(dirname "$0")/.."

ENV=${ENV:-/data/venvs/loopwatt}
OUT=${OUT:-results/smolvla_feasibility_nano.csv}
REPS=${REPS:-3}
CLOCKS=${CLOCKS:-"1020 918 816 714 612 510 408 306"}
STEPS=${STEPS:-1,2,4,10}
ENGINE_DIR=${ENGINE_DIR:-}          # set to sweep trt_fp16_expert instead of native
ENG=""; [ -n "$ENGINE_DIR" ] && ENG="--engine-dir $ENGINE_DIR"
MODE=2                                   # MAXN_SUPER; see the table in bench/set_power_state.sh
PY="$ENV/bin/python"
[ -x "$PY" ] || { echo "no venv python at $PY" >&2; exit 1; }

LOG=results/lw_vla_sweep_nano_$(date +%m%d_%H%M).log
mkdir -p results
exec > >(tee -a "$LOG") 2>&1

# Either run it under sudo (unattended: the ticket lasts the whole run) or let it ask once.
if [ "$(id -u)" = 0 ]; then
  KA=""
  RUNAS=${SUDO_USER:-shawnkat}
  # Ubuntu sets fs.protected_regular=1, so root cannot O_CREAT-open another user's file in a
  # sticky world-writable dir -- which is exactly /tmp/lw_gpu.lock. Root therefore cannot take
  # the GPU lock at all. Only the power-state writes need root; drop to the user for the bench.
  AS_USER="sudo -u $RUNAS env HF_HOME=${HF_HOME:-/data/hf}"
else
  echo "Enter the sudo password once."
  sudo -v || exit 1
  while true; do sudo -n true; sleep 50; done & KA=$!
  RUNAS=$USER
  AS_USER=""
fi

# Shawn's board: hand it back as we found it, on every exit path including a dropped SSH session.
cleanup() {
  echo; echo "=== restoring the board ==="
  sudo -n bash bench/set_power_state.sh restore || echo "RESTORE FAILED -- check by hand" >&2
  [ -n "$KA" ] && kill $KA 2>/dev/null
  # root-run sweeps would otherwise leave root-owned results in a user tree
  chown -R "$RUNAS" results 2>/dev/null || true
}
trap cleanup EXIT INT TERM HUP

cur=$(nvpmodel -q 2>/dev/null | grep -A1 -i "NV Power Mode" | tail -1)
echo "nvpmodel before: $cur"

for rep in $(seq 1 "$REPS"); do
  for G in $CLOCKS; do
    TAG=$(sudo -n bash bench/set_power_state.sh $MODE $G) || { echo "state $G failed" >&2; continue; }
    sleep 3
    $AS_USER flock /tmp/lw_gpu.lock "$PY" analysis/smolvla_feasibility.py \
      --tag "$TAG" --board orin_nano --rep "$rep" --steps "$STEPS" --cams 2 \
      --iters 15 --warmup 3 --out "$OUT" $ENG || echo "bench failed at $TAG rep $rep" >&2
  done
done
echo "NANO SMOLVLA SWEEP DONE -> $OUT"
