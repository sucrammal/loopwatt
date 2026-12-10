#!/usr/bin/env bash
# Round 2. Round 1 established three things:
#
#   * bpmp/rate reports 3199 MHz always -- it is the configured maximum, not the live clock, so
#     reading it back can never tell you whether a cap took. set_power_state.sh was reading it.
#   * the live clock is /sys/kernel/debug/clk/emc/clk_rate, and at idle it sits at 204 MHz
#     whatever the cap is. So a cap cannot be verified at idle: it has to be tested under load.
#   * emc_iso_cap is absent on this kernel and bpmp/max_rate rejects writes (EINVAL).
#
# That leaves the two writable CCF nodes round 1 did not try: clk_max_rate (a ceiling) and
# clk_rate (a direct set). This probe tries both, each time driving a real memory load so the
# governor has a reason to ramp, and samples the live clock while the load runs.
#
#   sudo bash bench/emc_probe.sh [target MHz]      # default 2133; restores everything after
set -uo pipefail

TARGET=${1:-2133}
HZ=$((TARGET * 1000000))
BPMP=/sys/kernel/debug/bpmp/debug/clk/emc
CLK=/sys/kernel/debug/clk/emc

[ "$(id -u)" = 0 ] || { echo "needs root: sudo bash $0 $*" >&2; exit 1; }

# This probe drives a deliberate GPU load, so running it next to a grid corrupts the grid.
# It did, once: the first point of the replicate pass on 2026-11-13 came back at 92 ms where
# the other two passes agreed on 39 ms, because something else held the GPU. run_overnight.sh
# refuses to start beside a grid and run_grid.sh serialises chunk_bench behind LOCK, but this
# script was outside both. Now it takes the same lock, and says so rather than queueing
# silently for however long the grid has left.
LOCK=/tmp/lw_gpu.lock          # the same lock run_grid.sh wraps chunk_bench in
busy=$(pgrep -f 'bench/(run_grid|run_rail_grid|chunk_bench|run_overnight|rail_split)' | grep -v "^$$\$" | head -1)
if [ -n "$busy" ]; then
  echo "a grid is running (pid $busy) and this probe would contend with it for the GPU:" >&2
  ps -o pid=,etime=,args= -p "$busy" >&2
  echo "wait for it, or stop it with: pkill -f 'bench/(run_grid|run_rail_grid|chunk_bench|run_overnight|rail_split)'" >&2
  exit 1
fi
# Shared helper: a plain `exec 9>` here failed for root, because fs.protected_regular refuses an
# O_CREAT open of another user's file in /tmp. See bench/gpu_lock.sh.
GPU_LOCK=$LOCK
. "$(dirname "$0")/gpu_lock.sh"
take_gpu_lock || exit 1

# The venv belongs to the invoking user, not to root.
UHOME=$(eval echo "~${SUDO_USER:-$USER}")
PY="$UHOME/lw310/bin/python"
[ -x "$PY" ] || PY=$(command -v python3)

live()  { awk '{printf "%.0f", $1/1e6}' "$CLK/clk_rate" 2>/dev/null || echo '?'; }
ceil()  { awk '{printf "%.0f", $1/1e6}' "$CLK/clk_max_rate" 2>/dev/null || echo '?'; }
tstat() { timeout 4 tegrastats --interval 500 2>/dev/null | head -1 |
          grep -o 'EMC_FREQ [0-9]*%@[0-9]*' || echo 'EMC_FREQ n/a'; }

# A memory load, so the governor has a reason to leave 204 MHz. Large fp32 matmuls on the GPU
# move enough bytes to pull EMC to its ceiling within a second or so.
load_bg() {
  "$PY" - <<'PYEOF' >/dev/null 2>&1 &
import time
try:
    import torch
    a = torch.randn(8192, 8192, device="cuda")
    b = torch.randn(8192, 8192, device="cuda")
    t = time.time()
    while time.time() - t < 9:
        a @ b
    torch.cuda.synchronize()
except Exception:
    time.sleep(9)
PYEOF
  LOAD_PID=$!
}

sample() {   # highest live rate seen over ~6 s of load
  local hi=0 v
  for _ in $(seq 12); do v=$(live); [ "$v" -gt "$hi" ] 2>/dev/null && hi=$v; sleep 0.5; done
  echo "$hi"
}

measure() {  # measure <label>
  load_bg; sleep 1.5
  local peak; peak=$(sample)
  local ts; ts=$(tstat)
  wait "$LOAD_PID" 2>/dev/null
  printf '  %-30s peak live = %-6s MHz   ceiling = %-6s MHz   %s\n' "$1" "$peak" "$(ceil)" "$ts"
}

echo "=== baseline, uncapped ==="
measure "no cap"

echo
echo "=== candidate C: nvpmodel_clk_cap, the node nvpmodel itself uses ==="
# This is the one that works on both boards, and the one October's runs used. Kept first among
# the candidates for that reason. It SNAPS to the nearest valid DVFS point instead of refusing an
# invalid one, so the readback is the only record of what was really set.
NVCAP=/sys/kernel/nvpmodel_clk_cap/emc
if [ -w "$NVCAP" ]; then
  nv_orig=$(cat "$NVCAP")
  echo $((WANT_MHZ * 1000000)) > "$NVCAP" 2>/dev/null
  nv_got=$(awk '{printf "%.0f", $1/1e6}' "$NVCAP")
  report "nvpmodel_clk_cap -> ${nv_got} MHz"
  echo "$nv_orig" > "$NVCAP"
  report "restored"
else
  echo "  $NVCAP absent or not writable"
fi

echo
echo "=== candidate D: clk_max_rate, a ceiling ==="
if [ -w "$CLK/clk_max_rate" ]; then
  was=$(cat "$CLK/clk_max_rate")
  if echo "$HZ" > "$CLK/clk_max_rate" 2>/dev/null; then
    measure "clk_max_rate = $TARGET"
  else
    echo "  write rejected (EINVAL)"
  fi
  echo "$was" > "$CLK/clk_max_rate" 2>/dev/null
  measure "restored"
else
  echo "  not writable"
fi

echo
echo "=== candidate E: clk_rate, a direct set ==="
if [ -w "$CLK/clk_rate" ]; then
  was_bpmp=$(cat "$BPMP/rate")
  echo 1 > "$BPMP/mrq_rate_locked" 2>/dev/null
  if echo "$HZ" > "$CLK/clk_rate" 2>/dev/null; then
    measure "clk_rate = $TARGET"
  else
    echo "  write rejected (EINVAL)"
  fi
  echo "$was_bpmp" > "$CLK/clk_rate" 2>/dev/null
  echo 0 > "$BPMP/mrq_rate_locked" 2>/dev/null
  measure "restored"
else
  echo "  not writable"
fi

echo
echo "A cap has taken when the peak live rate under load stops at ~$TARGET instead of 3199."
echo "The ceiling column echoing $TARGET back proves only that the file accepted the write."
