#!/usr/bin/env bash
# Which node on this kernel actually caps the memory clock?
#
#   sudo bash bench/emc_probe.sh            # probe, then put everything back
#   sudo bash bench/emc_probe.sh 2133       # try a specific target (default 2133)
#
# Background: set_power_state.sh caps EMC by writing the bpmp debugfs rate with mrq_rate_locked
# set. On 2026-11-13 that stopped working -- bpmp accepts the write and keeps reporting 3199 MHz.
# The October emccap runs were done by hand, outside this repo, so there is no record of which
# node they used, and the three candidates behave differently:
#
#   bpmp rate          an MRQ_CLK rate *request*; on Orin this acts as a floor, so asking for
#                      less than the current rate legitimately changes nothing
#   emc_iso_cap        nvpmodel's own EMC cap, in kHz -- a ceiling, which is what we want
#   devfreq max_freq   present on some Orin kernels, absent on others
#
# Read-only until the write section, and it restores every node it touched on the way out.
set -uo pipefail

TARGET_MHZ=${1:-2133}
BPMP=/sys/kernel/debug/bpmp/debug/clk/emc
CLK=/sys/kernel/debug/clk/emc
ISO=/sys/kernel/nvpmodel_emc_cap/emc_iso_cap

[ "$(id -u)" = 0 ] || { echo "needs root: sudo bash $0 $*" >&2; exit 1; }

say() { printf '%-46s %s\n' "$1" "$2"; }

# Every way we know of to ask what the memory clock is doing right now. They do not always agree,
# which is itself worth seeing: a node that reports the value you wrote is not proof the hardware
# moved, so tegrastats is the tie-breaker -- it reads the live counter.
observe() {
  local out=""
  [ -r "$BPMP/rate" ]  && out="$out bpmp=$(awk '{printf "%.0f", $1/1e6}' "$BPMP/rate")"
  [ -r "$CLK/clk_rate" ] && out="$out clk=$(awk '{printf "%.0f", $1/1e6}' "$CLK/clk_rate")"
  [ -r "$ISO" ] && out="$out iso_cap=$(awk '{printf "%.0f", $1/1000}' "$ISO")"
  local ts
  ts=$(timeout 3 tegrastats --interval 500 2>/dev/null | head -1 | grep -o 'EMC_FREQ[^ ]*' || true)
  [ -n "$ts" ] && out="$out $ts"
  echo "$out"
}

echo "=== what exists ==="
for f in "$BPMP/rate" "$BPMP/max_rate" "$BPMP/min_rate" "$BPMP/mrq_rate_locked" \
         "$CLK/clk_rate" "$CLK/clk_max_rate" "$ISO"; do
  if [ -e "$f" ]; then
    say "$f" "exists$([ -w "$f" ] && echo ', writable')  = $(cat "$f" 2>/dev/null || echo '?')"
  else
    say "$f" "absent"
  fi
done
for d in /sys/class/devfreq/*emc* /sys/class/devfreq/*mc*; do
  [ -d "$d" ] && say "$d" "devfreq node present: $(cat "$d/cur_freq" 2>/dev/null)"
done

echo
echo "=== baseline ==="
say "before any write" "$(observe)"

HZ=$((TARGET_MHZ * 1000000))
KHZ=$((TARGET_MHZ * 1000))
restore=()

echo
echo "=== candidate A: bpmp mrq_rate_locked + rate (what the repo does today) ==="
if [ -w "$BPMP/mrq_rate_locked" ] && [ -w "$BPMP/rate" ]; then
  was=$(cat "$BPMP/rate")
  echo 1 > "$BPMP/mrq_rate_locked"; echo "$HZ" > "$BPMP/rate"; sleep 2
  say "asked for ${TARGET_MHZ} MHz" "$(observe)"
  echo "$was" > "$BPMP/rate"; echo 0 > "$BPMP/mrq_rate_locked"; sleep 1
  say "restored" "$(observe)"
else
  say "skipped" "not writable"
fi

echo
echo "=== candidate B: bpmp max_rate (a ceiling rather than a request) ==="
if [ -w "$BPMP/max_rate" ]; then
  was=$(cat "$BPMP/max_rate")
  echo "$HZ" > "$BPMP/max_rate"; sleep 2
  say "asked for ${TARGET_MHZ} MHz" "$(observe)"
  echo "$was" > "$BPMP/max_rate"; sleep 1
  say "restored" "$(observe)"
else
  say "skipped" "absent or not writable"
fi

echo
echo "=== candidate C: nvpmodel emc_iso_cap, in kHz ==="
if [ -w "$ISO" ]; then
  was=$(cat "$ISO")
  echo "$KHZ" > "$ISO"; sleep 2
  say "asked for ${TARGET_MHZ} MHz (${KHZ} kHz)" "$(observe)"
  echo "$was" > "$ISO"; sleep 1
  say "restored (was $was kHz)" "$(observe)"
else
  say "skipped" "absent or not writable"
fi

echo
echo "=== final state ==="
say "after restore" "$(observe)"
echo
echo "Report the candidate whose line shows EMC actually at ~${TARGET_MHZ} MHz."
echo "A node that echoes the value back but leaves EMC_FREQ unchanged has not capped anything."
