#!/usr/bin/env bash
# Steady-state per-rail idle vs busy power on the Orin Nano. Nano counterpart of run_rail_grid.sh.
#
# WHY THIS EXISTS. jetson/lw_vla_sweep_nano.sh measures each cell over a 2.6-15.2 s window. That is
# the same mistake run_rail_grid.sh was written to correct on the AGX: a short window catches the
# devfreq ramp, and there the idle column read 9028 mW where a 20 s window read 7036 -- a 28% error
# on exactly the quantity the duty-cycle bound divides by. The Nano grid inherits the defect, so
# its power columns cannot be quoted until this runs.
#
# WHAT IS DIFFERENT HERE. The Nano carries CPU and GPU on ONE rail (VDD_CPU_GPU_CV), so unlike the
# AGX there is no way to attribute the busy-minus-idle delta to the GPU alone. What this can still
# do is bound it: VDD_IN gives the whole module, VDD_SOC the uncore, and the CPU-only run already
# in results/rail_split_nano.csv gives the other bracket. Report bounds, never a split.
#
# The load is SmolVLA at K=1 -- the operating point -- not a synthetic burner, so the busy figure
# is the one the E_succ composition actually needs.
#
#   sudo bash bench/run_rail_grid_nano.sh                  # ~12 min for 4 states
#   STATES="2 1020|2 408" sudo bash bench/run_rail_grid_nano.sh
set -uo pipefail
cd "$(dirname "$0")/.."

[ "$(id -u)" = 0 ] || { echo "needs root (power states): sudo bash $0" >&2; exit 1; }

ENV=${ENV:-/data/venvs/loopwatt}
PY="$ENV/bin/python"
OUT=${OUT:-results/rail_split_nano_steady.csv}
RUNAS=${SUDO_USER:-shawnkat}
UHOME=$(eval echo "~$RUNAS")
IDLE_S=${IDLE_S:-25}
BUSY_S=${BUSY_S:-25}
[ -x "$PY" ] || { echo "no venv python at $PY" >&2; exit 1; }

# K=1 for 60 s: longer than BUSY_S so the sampler always sees a fully loaded board, never a tail.
LOAD="$PY analysis/smolvla_feasibility.py --load-seconds 60 --load-run chunk_k1 --cams 2 --steps 1"

restore() {
  echo; echo "=== restoring the board ==="
  bash bench/set_power_state.sh restore || echo "RESTORE FAILED -- check by hand" >&2
  chown -R "$RUNAS" results 2>/dev/null || true
}
trap restore EXIT INT TERM HUP

# Deliberately does NOT match run_rail_grid_nano: this script's own sudo parent carries that
# name on its command line, so including it makes the guard fire on itself every time.
busy=$(pgrep -f 'lw_vla_sweep_nano.sh|bench/chunk_bench.py|bench/run_grid.sh|bench/run_overnight.sh' | head -1)
[ -n "$busy" ] && { echo "another board measurement is running (pid $busy); not starting" >&2; exit 1; }

# The states that can compete for the E_succ optimum: fastest, two middles, slowest.
STATES=${STATES:-"2 1020|2 612|2 408|2 306"}
IFS="|" read -ra _STATES <<< "$STATES"
for state in "${_STATES[@]}"; do
  # shellcheck disable=SC2086
  set -- $state
  echo; echo "################ mode $1, gpu $2 ################"
  tag=$(bash bench/set_power_state.sh "$1" "$2") || { echo "set_power_state failed; skipping" >&2; continue; }
  echo "tag=$tag"
  sleep 5                       # past the mode-change settling measured on the AGX
  # As the invoking user: the venv, HF cache and results file are theirs, and fs.protected_regular
  # stops root taking /tmp/lw_gpu.lock in the first place.
  sudo -u "$RUNAS" env HOME="$UHOME" HF_HOME=/data/hf "$PY" bench/rail_split.py \
      --board orin_nano --idle-s "$IDLE_S" --busy-s "$BUSY_S" --load-cmd "$LOAD" --tag "$tag" --out "$OUT" \
      --note "nano steady-state, SmolVLA K=1 load" || echo "rail_split failed for $tag" >&2
done
echo; echo "=== done -> $OUT ==="
