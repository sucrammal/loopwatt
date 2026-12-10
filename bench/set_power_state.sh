#!/usr/bin/env bash
# One grid point for the R2 latency/power grid: set the nvpmodel mode, pin the GPU clock, pin the fan.
# Needs root. Prints the --tag for chunk_bench.py on stdout, and a provenance line on stderr.
#
# Usage:
#   sudo bash bench/set_power_state.sh <mode id> <gpu MHz | max | min>
#   sudo bash bench/set_power_state.sh restore      # unpin GPU, fan back to nvfancontrol, mode 0
#
# The mode is set first because every mode caps the GPU clock (and 15 W also caps the memory clock),
# so the requested clock is clamped to what the mode allows. Runs on both boards; everything
# board-specific is read from the board itself (/etc/nvpmodel.conf, sysfs), except the restore mode
# and the reboot rule in step 1.
#
# AGX Orin 64 GB (JetPack 6.0), from /etc/nvpmodel.conf:
#
#   id  name       GPU cap      EMC cap      CPU cap
#   0   MAXN       1300.5 MHz   uncapped     uncapped
#   1   MODE_15W   408 MHz      2133 MHz     1113.6 MHz
#   2   MODE_30W   612 MHz      uncapped     1728 MHz
#   3   MODE_50W   816 MHz      uncapped     1497.6 MHz
#
# Orin Nano Super dev kit (JetPack 6.2.1), from /etc/nvpmodel.conf:
#
#   id  name         GPU cap      EMC cap      CPU cap          TPC mask
#   0   15W          612 MHz      2133 MHz     1497.6 MHz       240
#   1   25W          918 MHz      3199 MHz     1344 MHz         240
#   2   MAXN_SUPER   uncapped     uncapped     uncapped         240
#   3   7W           408 MHz      2133 MHz     960 MHz, 4 cores 252
#   GPU steps: 306 408 510 612 714 816 918 1020 MHz. Default mode (PM_CONFIG DEFAULT) = 1.
#
# On the Nano, every mode change needs a reboot once CUDA has run (see step 1), so the mode is
# effectively fixed per boot and the live knob is the GPU clock. Run the Nano grid in MAXN_SUPER.
#
# restore goes to mode 0 on the AGX (the borrowing rule in README.md) and to the conf's
# DEFAULT mode on the Nano, whose mode 0 is 15W, not its max.
#
# jetson_clocks is deliberately NOT used: it pins the CPU and EMC as well, and it raised idle power
# from 7.0 W to 9.8 W. That would hide the idle differences between modes, which are what test #2
# measures and what dominates E_chunk at long T_a.
set -euo pipefail

MODEL=$(tr -d '\0' < /proc/device-tree/model 2>/dev/null || echo unknown)
# GPU devfreq node: gpu.0 on the AGX's L4T R36.3; fall back to the devfreq class entry (17000000.gpu)
# in case a newer L4T names the platform device differently.
GPU=$(echo /sys/devices/platform/gpu.0/devfreq/*)
[ -d "$GPU" ] || GPU=$(readlink -f /sys/class/devfreq/17000000.gpu 2>/dev/null || true)
FAN=$(echo /sys/devices/platform/pwm-fan/hwmon/hwmon*/pwm1)
if [ ! -e "$FAN" ]; then
  for h in /sys/class/hwmon/hwmon*; do
    [ "$(cat "$h/name" 2>/dev/null)" = pwmfan ] && [ -e "$h/pwm1" ] && { FAN=$h/pwm1; break; }
  done
fi
case "$MODEL" in
  *"Orin Nano"*) RESTORE_MODE=$(sed -n 's/.*PM_CONFIG DEFAULT=\([0-9]*\).*/\1/p' /etc/nvpmodel.conf | head -1) ;;
  *)             RESTORE_MODE=0 ;;
esac
RESTORE_MODE=${RESTORE_MODE:-0}
EMC=/sys/kernel/debug/bpmp/debug/clk/emc
# The node nvpmodel itself caps EMC through, and the one October's runs actually used (it is the
# path bench/emc_precision_grid.sh writes). The bpmp debugfs pair below rejects every write with
# EINVAL on both of our boards, which is why the EMC sweep looked like an unsettable knob for a
# day. Value is in Hz. Present on AGX Orin and Orin Nano alike.
EMCCAP=/sys/kernel/nvpmodel_clk_cap/emc
FAN_PWM=${FAN_PWM:-160}   # one fixed fan speed for every grid point; auto would vary with mode
EMC_MHZ=${EMC_MHZ:-}      # test #3: cap the memory clock too. There is no EMC devfreq node on this
                          # board; it goes through nvpmodel_clk_cap. Unset = leave EMC to the mode.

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
  printf 'n\n' | nvpmodel -m "$RESTORE_MODE" >/dev/null 2>&1 || true
  systemctl start nvfancontrol
  echo "restored: mode $RESTORE_MODE ($(nvpmodel -q 2>/dev/null | grep -i 'NV Power Mode' | sed 's/.*: //')), GPU $((lowest / 1000000))-$((highest / 1000000)) MHz, EMC unlocked, fan auto" >&2
  exit 0
fi

MODE=${1:?mode id (see the table above for this board) or 'restore'}
WANT=${2:?gpu clock in MHz, or max / min}

# 1. Is this mode reachable without a reboot? Exit 2 says "skip me, the grid can carry on";
# run_grid.sh treats it that way.
#
# AGX (gate G3): each mode sets TPC_POWER_GATING, which physically power-gates GPU SM clusters, and
# Orin cannot change that mask at runtime. So a mode is reachable only from one with the SAME mask:
#   mask 0   : MAXN (8 TPCs), MODE_50W (8 TPCs)   <- reachable from each other
#   mask 240 : MODE_30W (4 TPCs gated)            <- reboot
#   mask 248 : MODE_15W (5 TPCs gated)            <- reboot
#
# Nano (G3, found 2026-11-17): the mask does NOT predict it. 2 -> 1 asked for a reboot ("Golden image
# context is already created") although both modes have mask 240. Once any CUDA context exists,
# every mode change on the Nano needs a reboot, so any change of mode is treated as one.
tpc_mask() {
  awk -v m="$1" '/^< POWER_MODEL ID=/{inm = ($0 ~ "ID="m" ")}
                 inm && /TPC_POWER_GATING TPC_PG_MASK/{print $3; exit}' /etc/nvpmodel.conf
}
CUR_MODE=$(nvpmodel -q 2>/dev/null | tail -1)
needs_reboot=0
if [ "$MODE" != "$CUR_MODE" ]; then
  case "$MODEL" in
    *"Orin Nano"*) needs_reboot=1 ;;
    *) [ "$(tpc_mask "$MODE")" != "$(tpc_mask "$CUR_MODE")" ] && needs_reboot=1 ;;
  esac
fi
if [ "$needs_reboot" = 1 ]; then
  echo "REBOOT_REQUIRED: board is in mode $CUR_MODE, mode $MODE can't be reached live. Reach it with:" >&2
  echo "  sudo nvpmodel -m $MODE   # answer YES, the board reboots" >&2
  exit 2
fi

# 2. Mode. Skip nvpmodel when the board is already in $MODE: on the Nano, even a same-mode request
# (2 -> 2) prints the "Reboot required" warning once CUDA has run, and it changes nothing anyway.
out=""
[ "$MODE" = "$CUR_MODE" ] || out=$(printf 'n\n' | nvpmodel -m "$MODE" 2>&1 || true)
grep -qi reboot <<<"$out" && echo "WARNING: mode $MODE asked for a reboot -- record this for G3: $out" >&2
now=$CUR_MODE
for _ in $(seq 50); do
  now=$(nvpmodel -q 2>/dev/null | tail -1)
  [ "$now" = "$MODE" ] && break
  sleep 0.1
done
name=$(nvpmodel -q 2>/dev/null | grep -i "NV Power Mode" | sed 's/.*: //')
if [ "$(nvpmodel -q 2>/dev/null | tail -1)" != "$MODE" ]; then
  # Backstop: nvpmodel refused for a reason step 1 didn't predict. Skip the point, don't kill the grid.
  grep -qi reboot <<<"$out" && { echo "REBOOT_REQUIRED (nvpmodel said so): $out" >&2; exit 2; }
  echo "mode is still $now, wanted $MODE" >&2
  exit 1
fi

# 3. GPU clock, clamped to this mode's cap. The cap is read from /etc/nvpmodel.conf, NOT from
# max_freq: when the board is already in $MODE, nvpmodel -m may do nothing, and max_freq would still
# hold the previous grid point's pin (e.g. 510 MHz), silently clamping "max" to that.
gpu_cap() {
  awk -v m="$1" '/^< POWER_MODEL ID=/{inm = ($0 ~ "ID="m" ")}
                 inm && $1=="GPU" && $2=="MAX_FREQ"{print $3; exit}' /etc/nvpmodel.conf
}
cap=$(gpu_cap "$MODE")
{ [ -z "$cap" ] || [ "$cap" -lt 0 ]; } && cap=$highest   # -1 or missing = uncapped
[ "$cap" -gt "$highest" ] && cap=$highest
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
# EMC_LOCKED records whether the cap actually took, because it is what decides the tag suffix: a
# point tagged _emccapNNNN must really have been measured at NNNN MHz, or the row is mislabelled.
EMC_LOCKED=
if [ -n "$EMC_MHZ" ]; then
  if [ -w "$EMCCAP" ]; then
    uncapped=$(awk '{printf "%.0f", $1/1e6}' "$EMCCAP")
    echo $((EMC_MHZ * 1000000)) > "$EMCCAP"
    # The kernel SNAPS the request to the nearest valid DVFS point rather than taking it or
    # refusing it: 665 comes back 666, and 1866/1600/1331/1066/800 all come back 2133. So the
    # read-back is the only thing that knows what was really set, and EMC_GOT -- not EMC_MHZ --
    # is what the tag must carry. Measured points on both boards: 204, 666, 2133, 3199.
    #
    # ASK 665, NOT 666. The snap rounds UP to the nearest valid point, and the rate that reads
    # back as "666 MHz" is actually just under 666, so a request for 666 overshoots it and lands
    # on 2133. That is why October's tag is _emccap665: it is the request that works, not a typo.
    # The failure is silent and expensive -- it ran a duplicate of the 2133 arm for 4 minutes.
    EMC_GOT=$(awk '{printf "%.0f", $1/1e6}' "$EMCCAP")
    if [ "$EMC_GOT" != "$uncapped" ]; then
      EMC_LOCKED=1
      [ "$EMC_GOT" != "$EMC_MHZ" ] && \
        echo "note: asked EMC ${EMC_MHZ}MHz, kernel snapped to ${EMC_GOT}MHz; tagging ${EMC_GOT}" >&2
    else
      # Still a hard stop, but now only for the case that really is worthless: the cap snapped
      # all the way back to the uncapped ceiling, so this point would be a slow duplicate of the
      # uncapped grid. A snap to any OTHER rate is a real, distinct operating point -- relabel it
      # and keep it.
      echo "ERROR: asked EMC for ${EMC_MHZ}MHz; it snapped back to the uncapped ceiling" >&2
      echo "       ${uncapped}MHz, so this point duplicates the uncapped grid. Valid points on" >&2
      echo "       these boards are 204, 666, 2133, 3199 MHz. Run bench/emc_probe.sh to re-probe." >&2
      exit 1
    fi
  else
    echo "WARNING: EMC_MHZ=$EMC_MHZ but $EMCCAP is not writable (are you root?)" >&2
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
# EMC_GOT, never EMC_MHZ: the kernel snaps, so the requested rate is not the measured one.
# October's AGX rows are tagged _emccap665 and are the same physical point as _emccap666 here.
if [ -n "$EMC_LOCKED" ]; then tag="${tag}_emccap${EMC_GOT}"; fi
echo "$tag"                          # stdout: the --tag for chunk_bench.py
echo "state: board=$MODEL  mode=$MODE ($name)  gpu=${mhz}MHz (cap $((cap / 1000000)))  emc=$(emc_live)MHz live / $(emc_ceiling)MHz ceiling  fan_pwm=$(cat "$FAN" 2>/dev/null)" >&2
