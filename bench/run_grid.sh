#!/usr/bin/env bash
# The full R2 grid: nvpmodel mode x GPU clock x K x T_a, both engines, on the Jetson.
# Fills Table A (one inference) and Table B (one complete chunk) of docs/P1_guide.md in one pass.
#
# Usage, from the repo root on the Jetson, with ~/lw310 active:
#   sudo -v                       # cache the sudo timestamp; the script keeps it alive
#   bash bench/run_grid.sh            # both engines over every power state
#   EMC_MHZ=2133 bash bench/run_grid.sh tensorrt   # ...with the memory clock capped (tag: _emccap2133)
#   bash bench/run_grid.sh tensorrt   # TensorRT only (~37 min)
#   bash bench/run_grid.sh pytorch    # PyTorch only (~38 min)
#
# Each mode caps the GPU clock, so the clocks per mode are the ones that mode actually allows
# (set_power_state.sh clamps anything higher). 15 W only has two steps, 306 and 408 MHz, which is
# why the state list is 11 points and not 12.
#
# Both engines cover every power state. TensorRT is the deployment engine and gets K up to 32;
# PyTorch is the engine ablation and stops at K=16, because PyTorch K=32 is ~1.3 s even at MAXN and
# would stall every cell of the grid. Override with PT_KS / TRT_KS if you want those cells anyway.
set -euo pipefail

cd "$(dirname "$0")/.."
ENGINES=${*:-tensorrt pytorch}
# Validate the names. run_point treats anything that is not exactly "tensorrt" as PyTorch, so a
# typo -- "tensorrt" missing its last letter, say -- silently runs the wrong engine for hours and
# labels the rows pytorch. Caught the hard way on 2026-11-13.
for e in $ENGINES; do
  case "$e" in
    tensorrt|pytorch) ;;
    *) echo "unknown engine '$e'; use tensorrt, pytorch, or both" >&2; exit 1 ;;
  esac
done
ENGINE_DIR=${ENGINE_DIR:-export/engines/dp_h64_crop432x576}
OUT=${OUT:-results/chunk_bench.csv}
BUSY_S=${BUSY_S:-12}
DUTY_S=${DUTY_S:-12}
IDLE_S=${IDLE_S:-20}      # long enough for a clean P_idle per state (test #2)
LOCK=/tmp/lw_gpu.lock

# The deployed config, not the guide's frozen one. The trained checkpoints use resize_shape=None
# with crop_shape=(432, 576) -- 4x the pixels of resize 240x320, which costs only ~7 ms because the
# ResNet18 was launch-latency-bound at the small size. Horizon 64 is what the retrain targets; it
# costs no latency (the U-Net is memory-bound, so horizon 32 and 64 measure the same) and it is what
# makes T_a=32 deployable at all: the async constraint is T_a + d <= horizon - (n_obs_steps - 1).
SHAPE="--horizon 64 --resize 0 0 --crop-shape 432 576"

# mode id : gpu clocks in MHz, highest first. Descending modes so MAXN runs on the coolest board.
#
# MAXN gets the densest sweep because it is the controller's ACTUAL state space: 30W and 15W change
# TPC_PG_MASK, which power-gates GPU SM clusters and cannot be done without a reboot (gate G3), so
# a live controller can only move within mask 0 = {MAXN, 50W} x GPU clock. 30W and 15W stay in the
# grid as static baselines; each needs its own boot, and run_grid.sh skips whichever are unreachable
# from the mode the board came up in, then prints how to reach them.
# Every step the board actually exposes (306 408 510 612 714 816 918 1020 1122 1224 1300.5), not a
# subset: the error budget is a staircase in d = ceil(L/33.3ms), so the floor for a given K sits at
# whichever clock is the last one inside its step. 714 and 510 are the gaps that matter -- 714 sits
# between the K=16 floor (816) and the first clock that tips d from 3 to 4 (612), and 510 does the
# same for K=4 between 612 and 408. Already-measured states are skipped by SKIP_DONE.
# GRID_STATES overrides the list, semicolon separated, same "mode:clocks" syntax -- used by
# bench/run_overnight.sh to replicate just the bottom of the ladder, where the power curve
# flattens to inside a single run's resolution and one measurement per point cannot settle it:
#   SKIP_DONE=0 GRID_STATES="0:612 510 408 306;3:612 510 408 306" bash bench/run_grid.sh tensorrt
if [ -n "${GRID_STATES:-}" ]; then
  IFS=';' read -ra STATES <<< "$GRID_STATES"
else
STATES=(
  "0:max 1224 1122 1020 918 816 714 612 510 408 306"
  "3:816 714 612 510 408 306"
  "2:612 510 408 306"
  "1:408 306"
)
fi
PT_KS=${PT_KS:-"4 8 16"}      # PyTorch K=32 is ~1.3 s even at MAXN, so it stalls every cell
TRT_KS=${TRT_KS:-"4 8 16 32"}
# Orin Nano: every mode change needs a reboot once CUDA has run (G3), so the grid is MAXN_SUPER x all
# 8 GPU clocks. The mode can't move live there; the GPU clock is the controller's whole state space.
MODEL=$(tr -d '\0' < /proc/device-tree/model 2>/dev/null || echo unknown)
case "$MODEL" in *"Orin Nano"*) STATES=("2:max 918 816 714 612 510 408 306") ;; esac

sudo -n true 2>/dev/null || { echo "run 'sudo -v' first so the grid does not stop for a password"; exit 1; }
while true; do sudo -n true; sleep 50; done &   # keep the sudo timestamp alive for the whole run
KEEPALIVE=$!
# Always hand the board back: MAXN, clocks unpinned, EMC unlocked, fan returned to nvfancontrol.
# This runs on Ctrl-C and on any error too -- it is a borrowed board, so it must not be left pinned.
cleanup() {
  kill "$KEEPALIVE" 2>/dev/null || true
  sudo -n bash bench/set_power_state.sh restore 2>/dev/null ||
    echo "WARNING: could not restore the power state; run 'sudo bash bench/set_power_state.sh restore'"
}
trap cleanup EXIT INT TERM HUP   # HUP too: an unattended run must restore the board if the SSH session drops

SKIPPED=""

run_point() {   # run_point <mode> <mhz> <engine>
  local mode=$1 mhz=$2 engine=$3 tag extra ks rc
  set +e
  tag=$(sudo env EMC_MHZ="${EMC_MHZ:-}" FAN_PWM="${FAN_PWM:-160}" bash bench/set_power_state.sh "$mode" "$mhz")
  rc=$?
  set -e
  if [ "$rc" = 2 ]; then                        # needs a reboot: skip, keep the grid going
    case "$SKIPPED" in *" $mode"*) ;; *) SKIPPED="$SKIPPED $mode" ;; esac
    return 0
  fi
  [ "$rc" = 0 ] || { echo "set_power_state failed for mode $mode @ $mhz"; return 1; }
  sleep 3                                       # let the clock and the fan settle before measuring
  if [ "$engine" = tensorrt ]; then
    extra="--engine tensorrt --engine-dir $ENGINE_DIR"
    ks=$TRT_KS
    ename=tensorrt_fp16
  else
    extra=""
    ks=$PT_KS
    ename=pytorch
  fi
  # Resume: a state already measured at THIS shape is skipped, so an interrupted grid can be
  # restarted without redoing an hour of work. SKIP_DONE=0 forces a re-measure.
  #
  # "Measured" means every (K, T_a) duty cell is present, not merely that the tag appears. The
  # cheaper test -- does any row carry this tag -- marks a point done the moment its first cell
  # lands, so a point interrupted part-way through its K sweep would be skipped forever after.
  # That matters most for an unattended run, which is exactly when nobody is watching for it.
  want=$(( $(echo $ks | wc -w) * 3 ))        # K values x T_a in {8, 16, 32}
  if [ "${SKIP_DONE:-1}" = 1 ] && [ -f "$OUT" ]; then
    have=$(awk -F, -v t="$tag" -v e="$ename" \
      '$2==t && $3==e && $8=="none_crop432x576" && $11=="duty"{n++} END{print n+0}' "$OUT")
    if [ "$have" -ge "$want" ]; then
      echo "=== $tag  $engine: already in $OUT ($have/$want cells), skipping ==="
      return 0
    fi
    [ "$have" -gt 0 ] && echo "=== $tag  $engine: only $have/$want cells on file, re-measuring ==="
  fi
  echo "=== $tag  $engine  K=$ks ==="
  flock "$LOCK" python bench/chunk_bench.py --device cuda --tag "$tag" \
    --ks $ks --ta 8 16 32 --busy-s "$BUSY_S" --duty-s "$DUTY_S" --idle-s "$IDLE_S" \
    $SHAPE --out "$OUT" $extra
}

for engine in $ENGINES; do
  for s in "${STATES[@]}"; do
    mode=${s%%:*}
    for mhz in ${s#*:}; do run_point "$mode" "$mhz" "$engine"; done
  done
done

echo
echo "grid done -> $OUT   (the board is restored by the exit trap)"
if [ -n "$SKIPPED" ]; then
  echo
  echo "SKIPPED modes needing their own boot (gate G3, TPC power gating):$SKIPPED"
  for m in $SKIPPED; do
    echo "  sudo nvpmodel -m $m   # answer YES to reboot, then re-run this script"
  done
  echo "  sudo nvpmodel -m 0   # ...and YES again to come back to MAXN when done"
fi
echo
echo "feasibility and cheapest state per (K, T_a):"
echo "  python analysis/grid_report.py $OUT --resize none_crop432x576"
