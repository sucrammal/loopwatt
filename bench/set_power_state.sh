#!/usr/bin/env bash
# One grid point for the R2 latency/power grid: set the nvpmodel mode, pin the GPU clock, pin the fan.
# Needs root. Prints the --tag for chunk_bench.py on stdout, and a provenance line on stderr.
#
# Usage:
#   sudo bash bench/set_power_state.sh <mode id> <gpu MHz | max | min>
#   sudo bash bench/set_power_state.sh restore      # unpin GPU, fan back to nvfancontrol, mode 0
#
# The mode is set first because every mode caps the GPU clock (and 15 W also caps the memory clock),
# so the requested clock is clamped to what the mode allows. Modes on this board, from
# /etc/nvpmodel.conf (AGX Orin 64 GB):
#
#   id  name       GPU cap      EMC cap      CPU cap
#   0   MAXN       1300.5 MHz   uncapped     uncapped
#   1   MODE_15W   408 MHz      2133 MHz     1113.6 MHz
#   2   MODE_30W   612 MHz      uncapped     1728 MHz
#   3   MODE_50W   816 MHz      uncapped     1497.6 MHz
#
# jetson_clocks is deliberately NOT used: it pins the CPU and EMC as well, and it raised idle power
# from 7.0 W to 9.8 W. That would hide the idle differences between modes, which are what test #2
# measures and what dominates E_chunk at long T_a.
set -euo pipefail

GPU=$(echo /sys/devices/platform/gpu.0/devfreq/*)
FAN=$(echo /sys/devices/platform/pwm-fan/hwmon/hwmon*/pwm1)
EMC=/sys/kernel/debug/bpmp/debug/clk/emc
FAN_PWM=${FAN_PWM:-160}   # one fixed fan speed for every grid point; auto would vary with mode
EMC_MHZ=${EMC_MHZ:-}      # test #3: lock the memory clock too. There is no EMC devfreq node on this
                          # board, so it goes through bpmp debugfs. Unset = leave EMC to the mode.

[ "$(id -u)" = 0 ] || { echo "needs root: sudo bash $0 $*" >&2; exit 1; }
[ -d "$GPU" ] || { echo "no GPU devfreq node at $GPU" >&2; exit 1; }

lowest=$(tr ' ' '\n' < "$GPU/available_frequencies" | grep . | sort -n | head -1)
highest=$(tr ' ' '\n' < "$GPU/available_frequencies" | grep . | sort -n | tail -1)

# Three different numbers get called "the EMC rate", and the first version of this script read
# the wrong one. bpmp/rate is the configured MAXIMUM and reports 3199 MHz whatever you ask for.
# clk_rate is the live clock, which idles at 204 MHz regardless of any cap, so it proves nothing
# unless something is loading memory. clk_max_rate is the ceiling, which is the one a cap moves.
EMCCLK=/sys/kernel/debug/clk/emc
emc_live()    { [ -r "$EMCCLK/clk_rate" ]     && awk '{printf "%.0f", $1/1e6}' "$EMCCLK/clk_rate"     || echo "?"; }
emc_ceiling() { [ -r "$EMCCLK/clk_max_rate" ] && awk '{printf "%.0f", $1/1e6}' "$EMCCLK/clk_max_rate" || echo "?"; }
emc_rate()    { emc_live; }

if [ "${1:-}" = restore ]; then
  echo "$lowest" > "$GPU/min_freq"
  echo "$highest" > "$GPU/max_freq"
  [ -w "$EMC/mrq_rate_locked" ] && echo 0 > "$EMC/mrq_rate_locked"
  nvpmodel -m 0 >/dev/null 2>&1 || true
  systemctl start nvfancontrol
  echo "restored: mode MAXN, GPU $((lowest / 1000000))-$((highest / 1000000)) MHz, EMC unlocked, fan auto" >&2
  exit 0
fi

MODE=${1:?mode id (0 MAXN, 1 15W, 2 30W, 3 50W) or 'restore'}
WANT=${2:?gpu clock in MHz, or max / min}

# 1. Is this mode even reachable without a reboot? Each mode sets TPC_POWER_GATING, which physically
# power-gates GPU SM clusters, and Orin cannot change that mask at runtime. So a mode is reachable
# only from a mode with the SAME mask. On this board (gate G3):
#   mask 0   : MAXN (8 TPCs), MODE_50W (8 TPCs)   <- reachable from each other
#   mask 240 : MODE_30W (4 TPCs gated)            <- reboot
#   mask 248 : MODE_15W (5 TPCs gated)            <- reboot
# Exit 2 says "skip me, the grid can carry on"; run_grid.sh treats it that way.
tpc_mask() {
  awk -v m="$1" '/^< POWER_MODEL ID=/{inm = ($0 ~ "ID="m" ")}
                 inm && /TPC_POWER_GATING TPC_PG_MASK/{print $3; exit}' /etc/nvpmodel.conf
}
CUR_MODE=$(nvpmodel -q 2>/dev/null | tail -1)
if [ "$(tpc_mask "$MODE")" != "$(tpc_mask "$CUR_MODE")" ]; then
  echo "REBOOT_REQUIRED: mode $MODE needs TPC mask $(tpc_mask "$MODE"), the board is booted with" \
       "$(tpc_mask "$CUR_MODE") (mode $CUR_MODE). Reach it with:" >&2
  echo "  sudo nvpmodel -m $MODE   # answer YES, the board reboots" >&2
  exit 2
fi

# 2. Mode.
out=$(printf 'n\n' | nvpmodel -m "$MODE" 2>&1 || true)
grep -qi reboot <<<"$out" && echo "WARNING: mode $MODE asked for a reboot -- record this for G3: $out" >&2
for _ in $(seq 50); do
  now=$(nvpmodel -q 2>/dev/null | tail -1)
  [ "$now" = "$MODE" ] && break
  sleep 0.1
done
name=$(nvpmodel -q 2>/dev/null | grep -i "NV Power Mode" | sed 's/.*: //')
[ "$(nvpmodel -q 2>/dev/null | tail -1)" = "$MODE" ] || { echo "mode is still $now, wanted $MODE" >&2; exit 1; }

# 3. GPU clock, clamped to this mode's cap (nvpmodel has just rewritten max_freq to that cap).
cap=$(cat "$GPU/max_freq")
case "$WANT" in
  max) target=$cap ;;
  min) target=$lowest ;;
  *)   target=$((WANT * 1000000)) ;;
esac
[ "$target" -gt "$cap" ] && { echo "note: ${WANT} MHz is above mode $name's cap, using $((cap / 1000000)) MHz" >&2; target=$cap; }
# NEAREST available step at or below the cap -- not the nearest below the target, or asking for 1300
# would land on 1224 because the top step is 1300.5 MHz.
target=$(tr ' ' '\n' < "$GPU/available_frequencies" | grep . | sort -n |
  awk -v t="$target" -v c="$cap" '$1<=c{d=($1>t)?$1-t:t-$1; if (b=="" || d<b) {b=d; f=$1}} END{print f}')

echo "$lowest" > "$GPU/min_freq"     # drop the floor first so max_freq can move down
echo "$target" > "$GPU/max_freq"
echo "$target" > "$GPU/min_freq"
for _ in $(seq 50); do
  [ "$(cat "$GPU/cur_freq")" = "$target" ] && break
  sleep 0.1
done
cur=$(cat "$GPU/cur_freq")
[ "$cur" = "$target" ] || echo "WARNING: cur_freq is $cur, wanted $target (thermal or power cap?)" >&2

# 4. Memory clock, only when EMC_MHZ asks for it (test #3).
# EMC_LOCKED records whether the lock actually took, because it is what decides the tag suffix: a
# point tagged _emccapNNNN must really have been measured at NNNN MHz, or the row is mislabelled.
EMC_LOCKED=
if [ -n "$EMC_MHZ" ]; then
  if [ -w "$EMC/mrq_rate_locked" ] && [ -w "$EMC/rate" ]; then
    echo 1 > "$EMC/mrq_rate_locked"
    echo $((EMC_MHZ * 1000000)) > "$EMC/rate"
    # Read the rate back. bpmp silently rounds to the nearest supported EMC step, so a request
    # and a tag are not evidence the memory actually ran there; the read-back is.
    # Verify against the ceiling, not against bpmp/rate and not against the live clock.
    got=$(emc_ceiling)
    if [ "$got" = "$EMC_MHZ" ]; then
      EMC_LOCKED=1
    else
      # Hard stop rather than relabel. Tagging the point with the rate we actually got turns an
      # EMC sweep into a slow duplicate of the uncapped grid -- hours of board time measuring
      # something already on file. If the cap did not take, nothing downstream is worth having.
      echo "ERROR: asked EMC for ${EMC_MHZ}MHz; the ceiling is still ${got}MHz, so the cap did" >&2
      echo "       not take. This write path (bpmp mrq_rate_locked + rate) may never have been" >&2
      echo "       the one that worked -- October's EMC runs were done by hand, outside the repo." >&2
      echo "       Run 'sudo bash bench/emc_probe.sh' to find the node this kernel honours." >&2
      exit 1
    fi
  else
    echo "WARNING: EMC_MHZ=$EMC_MHZ but $EMC is not writable (mount debugfs as root?)" >&2
  fi
fi

# 5. Fan, pinned so it is the same for every grid point.
systemctl stop nvfancontrol 2>/dev/null || true
echo "$FAN_PWM" > "$FAN" 2>/dev/null || echo "WARNING: could not pin the fan at $FAN" >&2

mhz=$((target / 1000000))
tag="${name}_gpu${mhz}"
# The EMC cap has to be in the tag. Without it an EMC-capped point collides with the uncapped point
# at the same mode and clock, and run_grid.sh's SKIP_DONE then skips the whole memory sweep as
# already measured -- which is exactly what happened on the 2026-11-12 run, silently.
if [ -n "$EMC_LOCKED" ]; then tag="${tag}_emccap${EMC_MHZ}"; fi
echo "$tag"                          # stdout: the --tag for chunk_bench.py
echo "state: mode=$MODE ($name)  gpu=${mhz}MHz (cap $((cap / 1000000)))  emc=$(emc_live)MHz live / $(emc_ceiling)MHz ceiling  fan_pwm=$(cat "$FAN" 2>/dev/null)" >&2
