#!/usr/bin/env bash
# Unattended driver for the two things the grid is still missing: the memory clock crossed with
# every GPU clock, and a replicate of the bottom of the clock ladder. One log, one restore, and
# it survives the SSH session going away.
#
#   ssh jetson-agx
#   cd ~/loopwatt && source ~/lw310/bin/activate
#   PLAN=1 bash bench/run_overnight.sh        # list what would run; touches nothing
#   sudo -v                                   # password once, in this shell
#   tmux new -s grid 'bash bench/run_overnight.sh'
#   # ctrl-b then d to detach, then close the laptop.  Back in:  tmux attach -t grid
#
# tmux is what makes it unattended: the sweep is a child of the tmux server rather than of the
# SSH session, so a dropped connection cannot SIGHUP it. nohup would survive too, but then there
# is no way back into the run to watch it.
#
# Phases 1 and 2 resume -- a point with all its (K, T_a) cells on file is skipped -- so running
# this again in the morning after something died at 3am costs only the points actually missing.
# Phase 3 deliberately does not resume: its whole purpose is to measure already-measured points
# again.
set -uo pipefail   # deliberately not -e: one phase failing must not cancel the phases after it

cd "$(dirname "$0")/.."
OUT=${OUT:-results/chunk_bench.csv}
STAMP=$(date +%Y%m%d_%H%M)
LOG=logs/overnight_$STAMP.log
mkdir -p logs

# The bottom four steps, where power flattens to 0.1-0.4% and one run per point cannot tell a
# real turn in the curve from noise. Two more passes gives n=3 at each.
REPL_STATES="0:612 510 408 306;3:612 510 408 306"
REPL_PASSES=${REPL_PASSES:-2}

# Mirrors the mode table in bench/set_power_state.sh and the STATES list in bench/run_grid.sh.
# Only PLAN uses it, and PLAN must not touch the board, so it cannot ask what the board would do.
ALL_STATES=("MAXN:1300 1224 1122 1020 918 816 714 612 510 408 306" \
            "MODE_50W:816 714 612 510 408 306")

cells() {   # cells <tag> -> duty cells already on file for it
  awk -F, -v t="$1" -v e=tensorrt_fp16 \
    '$2==t && $3==e && $8=="none_crop432x576" && $11=="duty"{n++} END{print n+0}' "$OUT"
}

plan() {
  local total=0 run=0
  printf '%-34s %-6s %s\n' "point" "" "cells on file"
  for emc in 2133 665; do
    echo "-- memory capped to ${emc} MHz --"
    for ms in "${ALL_STATES[@]}"; do
      for mhz in ${ms#*:}; do
        local tag="${ms%%:*}_gpu${mhz}_emccap${emc}" have
        have=$(cells "$tag"); total=$((total + 1))
        if [ "$have" -ge 12 ]; then printf '%-34s %-6s %s\n' "$tag" "skip" "$have/12"
        else printf '%-34s %-6s %s\n' "$tag" "RUN" "$have/12"; run=$((run + 1)); fi
      done
    done
  done
  echo "-- replicate, $REPL_PASSES extra passes, no skipping --"
  local n=0 ms2
  IFS=';' read -ra ms2 <<< "$REPL_STATES"
  for ms in "${ms2[@]}"; do n=$((n + $(echo "${ms#*:}" | wc -w))); done
  local rep=$((n * REPL_PASSES))
  total=$((total + rep)); run=$((run + rep))
  echo "  ${REPL_STATES//;/ and } x $REPL_PASSES  ->  $rep points"
  echo
  echo "$run of $total points would run, ~5 min each: about $((run * 5 / 60))h $((run * 5 % 60))m."
  echo "30 W and 15 W are absent by design: they change TPC_PG_MASK and need their own boot (G3)."
}

if [ "${PLAN:-0}" = 1 ]; then plan; exit 0; fi

# Two grids at once would be worse than one: each sets the board's power state outside the GPU
# lock, so they would re-pin the clock under each other and every number from both would be junk.
busy=$(pgrep -f 'bench/(run_grid|chunk_bench)' | grep -v "^$$\$" | head -1)
if [ -n "$busy" ]; then
  echo "a grid is already running (pid $busy):" >&2
  ps -o pid=,etime=,args= -p "$busy" >&2
  echo "let it finish, or stop it with: pkill -f 'bench/(run_grid|chunk_bench)'" >&2
  echo "then confirm the board came back: sudo bash bench/set_power_state.sh restore" >&2
  exit 1
fi

python -c 'import tensorrt, torch' 2>/dev/null ||
  { echo "activate the venv first: source ~/lw310/bin/activate" >&2; exit 1; }
sudo -n true 2>/dev/null ||
  { echo "run 'sudo -v' first, in this same shell, or every phase stops for a password" >&2; exit 1; }

before=$(wc -l < "$OUT")
{
  echo "=== overnight run $STAMP ==="
  sudo -n nvpmodel -q 2>&1 | tr '\n' ' '; echo
  echo "rows in $OUT at start: $before"

  for emc in 2133 665; do
    echo; echo "######## phase: memory capped to ${emc} MHz ########"; date
    EMC_MHZ="$emc" bash bench/run_grid.sh tensorrt
    echo "-> exit $?, rows now $(wc -l < "$OUT")"
  done

  for pass in $(seq 1 "$REPL_PASSES"); do
    echo; echo "######## phase: replicate of the bottom four clocks, pass $pass/$REPL_PASSES ########"; date
    SKIP_DONE=0 GRID_STATES="$REPL_STATES" bash bench/run_grid.sh tensorrt
    echo "-> exit $?, rows now $(wc -l < "$OUT")"
  done

  echo; echo "######## restoring the board ########"
  sudo -n bash bench/set_power_state.sh restore
  date
  after=$(wc -l < "$OUT")
  echo "rows: $before -> $after  (+$((after - before)))"
  echo
  echo "then, on the Mac:"
  echo "  scp jetson-agx:~/loopwatt/$OUT results/chunk_bench.csv"
  echo "  python analysis/join_table.py --grid results/chunk_bench.csv --quality results/stale_sweep_h64.csv"
} 2>&1 | tee "$LOG"

echo
echo "log: $LOG"
