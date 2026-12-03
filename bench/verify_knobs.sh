#!/usr/bin/env bash
# Verify the two knobs that were closed by INFERENCE rather than by measurement: the EMC cap and
# CPU core offlining. ~20 minutes, one sudo session.
#
# WHY THESE TWO AND NOT THE OTHERS. The 2026-12-01 checkpoint closed most of the knob doc by
# measurement. Two were closed by argument:
#
#   * The EMC cap was never actually ruled out. `emccap2133` was the BEST state in the frontier
#     (96.2 ms against 98.7 ms uncapped) and `emccap665` was ruled out on latency (+48%). The
#     caps in between -- 1600, 1331, 1066 -- have never been measured, and the power half of even
#     the 2133 result comes from the retracted 1.5-3 s window data.
#   * Core offlining was ruled out from a ceiling: idle `VDD_CPU_CV` is 250 mW against a 17137 mW
#     full-tilt capability, so C7/CC7 must already be gating. That argument does not cover CLUSTER
#     gating: CC7 needs every core in a cluster quiescent, so one stray timer can hold a cluster
#     awake and offlining would then have something real to collect.
#
# WHAT THE GATES ARE, STATED BEFORE THE RUN. The screening rule from the checkpoint is that a knob
# is worth anything only if it costs ZERO delay steps, because one step from d=4 raises the
# arm-only E_succ floor from 266 J to 370 J against a whole-episode SoC budget of ~48 J.
#
#   EMC:  a cap is a CANDIDATE only if it leaves d unchanged against the uncapped baseline in this
#         same run. Power is measured too, but it cannot rescue a cap that costs a step.
#   CPU:  offlining is a CANDIDATE only if idle `VDD_CPU_CV` falls by more than 50 mW -- which
#         would mean cluster gating was incomplete. The replicate floor is 0.024 W, so 50 mW is
#         ~2x it.
#   SPIN: the GPU-wait is worth fixing only if a busy-wait draws more than 200 mW above a sleep.
#
# VERIFYING THE CAP IS THE HARD PART. At idle the EMC clock sits at its minimum whatever the cap,
# so an idle readback proves nothing -- this is why an overnight sweep once produced 108 cells that
# were within 0.3% of their controls. The live rate must be sampled UNDER LOAD, and the node that
# actually works is /sys/kernel/nvpmodel_clk_cap/emc (what ~/lw_vla_sweep.sh uses).
# bench/emc_probe.sh wrote to bpmp debugfs and CCF instead and never applied anything; it should be
# deleted, not fixed.
#
# THE BORROWED BOARD. Restores on EXIT, INT, TERM and HUP: EMC cap to its original value, every CPU
# core back online, power state to MAXN with clocks unpinned and the fan back to nvfancontrol.
#
#   sudo bash bench/verify_knobs.sh
set -uo pipefail
cd "$(dirname "$0")/.."

[ "$(id -u)" = 0 ] || { echo "needs root: sudo bash $0" >&2; exit 1; }

OUT=${OUT:-results/knob_verify.csv}
UHOME=$(eval echo "~${SUDO_USER:-$USER}")
PY="$UHOME/lw310/bin/python"
[ -x "$PY" ] || { echo "no $PY; this runs on the AGX in the lw310 venv" >&2; exit 1; }

CAP=/sys/kernel/nvpmodel_clk_cap/emc
LIVE=/sys/kernel/debug/clk/emc/clk_rate
[ -w "$CAP" ] || { echo "$CAP not writable; is this the AGX?" >&2; exit 1; }
ORIG_CAP=$(cat "$CAP")
NCPU=$(nproc)

GPU_LOCK=/tmp/lw_gpu.lock
. bench/gpu_lock.sh
take_gpu_lock || exit 1

restore() {
  echo
  echo "=== restoring ==="
  echo "$ORIG_CAP" > "$CAP" 2>/dev/null && echo "  emc cap -> $(cat $CAP)"
  for c in $(seq 1 $((NCPU - 1))); do
    [ -w /sys/devices/system/cpu/cpu$c/online ] && echo 1 > /sys/devices/system/cpu/cpu$c/online 2>/dev/null
  done
  echo "  cores online -> $(grep -c ^processor /proc/cpuinfo) of $NCPU"
  bash bench/set_power_state.sh restore || echo "  RESTORE FAILED -- check mode/clocks/fan by hand" >&2
}
trap restore EXIT INT TERM HUP

run_rails() {   # run_rails <tag> <note> [load-cmd]
  sudo -u "${SUDO_USER:-$USER}" env HOME="$UHOME" "$PY" bench/rail_split.py \
    --idle-s 12 --busy-s 15 --tag "$1" --note "$2" --out "$OUT" \
    ${3:+--load-cmd "$3"} || echo "  rail_split failed for $1" >&2
}

echo "####################  PART 1: the EMC caps  ####################"
echo "gate: a cap is a candidate only if d is unchanged against uncapped."
TAG=$(bash bench/set_power_state.sh 0 max) && sleep 5
PREFIX="$PY $UHOME/smolvlm_prefix_bench.py --rounds 120 --out /tmp/kv_prefix.csv"

for MHZ in 3199 2133 1600 1331 1066; do
  echo
  echo "---- EMC cap $MHZ MHz ----"
  echo $((MHZ * 1000000)) > "$CAP"
  sleep 3
  echo "  cap node reads: $(awk '{printf "%.0f", $1/1e6}' $CAP) MHz"
  # Sample the LIVE rate under load, in the background, while the prefix bench runs.
  ( hi=0; for _ in $(seq 40); do
      v=$(awk '{printf "%.0f", $1/1e6}' "$LIVE" 2>/dev/null || echo 0)
      [ "${v:-0}" -gt "$hi" ] 2>/dev/null && hi=$v; sleep 0.5
    done; echo "$hi" > /tmp/kv_live_$MHZ ) &
  SAMPLER=$!
  run_rails "${TAG}_emccap${MHZ}" "EMC verify, cap=${MHZ}" "$PREFIX"
  wait $SAMPLER 2>/dev/null
  echo "  peak LIVE emc under load: $(cat /tmp/kv_live_$MHZ 2>/dev/null || echo '?') MHz  <- the cap applied only if this stops near $MHZ"
  tail -1 /tmp/kv_prefix.csv | awk -F, '{printf "  prefix_med=%s ms  d@20Hz=%s\n", $9, $14}'
done
echo "$ORIG_CAP" > "$CAP"

echo
echo "####################  PART 2: core offlining  ####################"
echo "gate: idle VDD_CPU_CV must fall by >50 mW for offlining to be a candidate."
bash bench/set_power_state.sh 0 max >/dev/null && sleep 3
for KEEP in $NCPU 8 4 2; do
  [ "$KEEP" -gt "$NCPU" ] && continue
  for c in $(seq 1 $((NCPU - 1))); do
    want=0; [ "$c" -lt "$KEEP" ] && want=1
    [ -w /sys/devices/system/cpu/cpu$c/online ] && echo $want > /sys/devices/system/cpu/cpu$c/online 2>/dev/null
  done
  sleep 3
  n_on=$(grep -c ^processor /proc/cpuinfo)
  echo
  echo "---- $n_on cores online (asked for $KEEP) ----"
  run_rails "agx_cores${n_on}" "core offlining, idle only, $n_on of $NCPU online"
done
for c in $(seq 1 $((NCPU - 1))); do
  [ -w /sys/devices/system/cpu/cpu$c/online ] && echo 1 > /sys/devices/system/cpu/cpu$c/online 2>/dev/null
done
sleep 3

echo
echo "####################  PART 3: does the GPU wait spin?  ####################"
echo "gate: busy-wait must exceed sleep by >200 mW on VDD_CPU_CV to be worth fixing."
cat > /tmp/kv_duty.py <<'PYEOF'
"""One GPU op then a 400 ms wait, at the operating point's duty cycle, two ways.

The real loop computes for ~100-180 ms of every 500 ms chunk and waits out the rest. If that wait
is a busy-wait on CUDA synchronisation rather than a sleep, the CPU burns full power doing nothing
and fixing it costs ZERO latency -- the only CPU-side knob the checkpoint left open. Argument is
"sleep" or "spin".
"""
import sys, time, torch
mode = sys.argv[1]
a = torch.randn(4096, 4096, device="cuda"); b = torch.randn(4096, 4096, device="cuda")
end = time.time() + 40
while time.time() < end:
    t = time.time()
    for _ in range(6):
        a @ b
    torch.cuda.synchronize()                      # ~100 ms of GPU work
    rest = 0.400 - (time.time() - t)
    if rest > 0:
        if mode == "sleep":
            time.sleep(rest)
        else:
            stop = time.time() + rest
            while time.time() < stop:
                pass
PYEOF
for MODE in sleep spin; do
  echo
  echo "---- GPU wait: $MODE ----"
  run_rails "agx_wait_${MODE}" "duty-cycle loop, wait implemented as $MODE" "$PY /tmp/kv_duty.py $MODE"
done

echo
echo "####################  verdict  ####################"
sudo -u "${SUDO_USER:-$USER}" env HOME="$UHOME" python3 - "$OUT" <<'PYEOF'
import csv, sys, collections
rows = list(csv.DictReader(open(sys.argv[1])))
g = collections.defaultdict(dict)
for r in rows:
    g[r["tag"]][(r["phase"], r["rail"])] = float(r["mean_mw"])

print("\n  EMC caps -- power only matters if d is unchanged (see the latency lines above):")
for tag in sorted(t for t in g if "emccap" in t):
    b = g[tag].get(("busy", "AGX_MODULE")); i = g[tag].get(("idle", "AGX_MODULE"))
    print(f"    {tag:<34} busy {b:>8.0f} mW   idle {i:>7.0f} mW" if b else f"    {tag}: incomplete")

print("\n  core offlining -- gate is >50 mW drop on idle VDD_CPU_CV:")
base = None
for tag in sorted((t for t in g if t.startswith("agx_cores")),
                  key=lambda t: -int(t.replace("agx_cores", ""))):
    v = g[tag].get(("idle", "VDD_CPU_CV"))
    if v is None: continue
    if base is None: base = v
    print(f"    {tag:<34} idle CPU {v:>7.1f} mW   delta {v - base:>+7.1f} mW"
          f"{'   <- CANDIDATE' if base - v > 50 else ''}")

print("\n  GPU wait -- gate is >200 mW on VDD_CPU_CV, spin over sleep:")
s = g.get("agx_wait_sleep", {}).get(("busy", "VDD_CPU_CV"))
p = g.get("agx_wait_spin", {}).get(("busy", "VDD_CPU_CV"))
if s and p:
    print(f"    sleep {s:.0f} mW   spin {p:.0f} mW   delta {p - s:+.0f} mW"
          f"{'   <- CANDIDATE, and it is latency-free' if p - s > 200 else '   -> closed'}")
else:
    print("    incomplete")
PYEOF
echo
echo "done. Board restore runs on exit."
