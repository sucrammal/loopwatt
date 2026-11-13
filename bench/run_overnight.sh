#!/usr/bin/env bash
# Unattended driver for the two things the grid is still missing: the memory clock crossed with
# every GPU clock, and a replicate of the bottom of the clock ladder. One log, one restore, and
# it survives the SSH session going away.
#
#   ssh jetson-agx
#   cd ~/loopwatt && source ~/lw310/bin/activate
#   PLAN=1 bash bench/run_overnight.sh        # list what would run; touches nothing
#
#   tmux new -s grid                          # open the session FIRST, then work inside it
#     cd ~/loopwatt && source ~/lw310/bin/activate
#     bash bench/run_overnight.sh             # it asks for your sudo password here
#   # ctrl-b then d to detach, then close the laptop.  Back in:  tmux attach -t grid
#
# Open tmux before anything else, rather than `tmux new -s grid '...'`. sudo's timestamp belongs
# to the terminal it was typed on, so a credential cached in the SSH shell is not valid in the
# tmux pane; and if the script does exit early, a tmux session started around a command closes
# with the reason still on it.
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
  mkdir -p logs
  echo "a grid is already running (pid $busy):
$(ps -o pid=,etime=,args= -p "$busy")
let it finish, or stop it with: pkill -f 'bench/(run_grid|chunk_bench)'
then confirm the board came back: sudo bash bench/set_power_state.sh restore" \
    | tee -a "logs/preflight_$STAMP.log" >&2
  exit 1
fi

# Every preflight failure also goes to a file. Started as `tmux new -s grid '<cmd>'`, the pane
# closes the instant the command exits and takes the reason with it; this is what is left.
PRE=logs/preflight_$STAMP.log
fail() { echo "$*" | tee -a "$PRE" >&2; echo "(also in $PRE)" >&2; exit 1; }

# Activate the venv rather than insisting it was already done. A tmux pane does not reliably
# inherit it, and losing four hours of board time to a forgotten `source` is a poor trade.
if ! python -c 'import tensorrt, torch' 2>/dev/null; then
  for v in "${VENV:-}" "$HOME/lw310" "$HOME/venv"; do
    [ -n "$v" ] && [ -r "$v/bin/activate" ] && { . "$v/bin/activate"; break; }
  done
fi
python -c 'import tensorrt, torch' 2>/dev/null ||
  fail "no venv with tensorrt and torch; tried \$VENV, ~/lw310, ~/venv -- activate it and re-run"
# sudo's timestamp is scoped to the tty (timestamp_type=tty, the default), so a `sudo -v` run in
# the SSH shell does NOT carry into a tmux pane -- that pane is a different terminal. Rather than
# make you remember which shell you typed it in, ask here, where the answer is always right.
if ! sudo -n true 2>/dev/null; then
  if [ -t 0 ]; then
    echo "sudo needs your password once; the grid keeps the timestamp alive from then on."
    sudo -v || fail "no sudo, no grid"
  else
    fail "no cached sudo credential and no terminal to ask on.
start tmux interactively instead:  tmux new -s grid
then inside it:  cd ~/loopwatt && bash bench/run_overnight.sh"
  fi
fi

before=$(wc -l < "$OUT")
{
  echo "=== overnight run $STAMP ==="
  sudo -n nvpmodel -q 2>&1 | tr '\n' ' '; echo
  echo "rows in $OUT at start: $before"

  # Replicates first, EMC second. The EMC cap is not currently taking on this kernel (see
  # bench/emc_probe.sh); set_power_state.sh now stops the moment the read-back disagrees, so a
  # broken EMC phase costs seconds rather than the night -- but only if the work that definitely
  # pays is already behind us.
  for pass in $(seq 1 "$REPL_PASSES"); do
    echo; echo "######## phase: replicate of the bottom four clocks, pass $pass/$REPL_PASSES ########"; date
    SKIP_DONE=0 GRID_STATES="$REPL_STATES" bash bench/run_grid.sh tensorrt
    echo "-> exit $?, rows now $(wc -l < "$OUT")"
  done

  for emc in 2133 665; do
    echo; echo "######## phase: memory capped to ${emc} MHz ########"; date
    EMC_MHZ="$emc" bash bench/run_grid.sh tensorrt
    rc=$?
    echo "-> exit $rc, rows now $(wc -l < "$OUT")"
    [ "$rc" = 0 ] || echo "   (EMC cap refused; run 'sudo bash bench/emc_probe.sh' in the morning)"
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
