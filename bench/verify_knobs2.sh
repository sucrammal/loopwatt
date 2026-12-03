#!/usr/bin/env bash
# Round 2 of the EMC / core-offlining verification. ~8 minutes. Fixes three defects in round 1.
#
# WHAT ROUND 1 GOT WRONG (bench/verify_knobs.sh, 2026-12-02):
#
#  1. THE LOAD NEVER RAN. The parent script took /tmp/lw_gpu.lock and then launched
#     smolvlm_prefix_bench.py, which takes the same lock -- so the bench died and every "busy"
#     window measured an idle board (GPU rail 2299 mW against 2668 mW idle, busy n=2). Every EMC
#     latency and busy-power cell is void. The parent must NOT hold the lock; its children do.
#  2. THE LIVE-CLOCK SAMPLER MISSED THE LOAD. It ran 20 s starting before rail_split.py's 12 s idle
#     phase, so it sampled idle plus model-loading and reported 204 MHz (the idle minimum) for
#     every cap INCLUDING uncapped. Sampling must span the whole run and take the max.
#  3. OFFLINING CORES BLINDS TEGRASTATS. With 8/4/2 cores online, tegrastats reported
#     `VDD_CPU_CV` as exactly 0.0 mW (sd 0.0, n=14) while 12 cores read 242.0 -- and the rail
#     reports normally again once the cores are back. The module total then fell by precisely the
#     missing 242 mW, which reads like a saving and is not one. This script reads the INA3221 hwmon
#     nodes directly instead, which is immune to it.
#
# WHAT ROUND 1 DID ESTABLISH, and why part 1 exists. Idle module power was 7051.7 mW uncapped
# against 6353-6382 mW at every cap from 2133 down to 1066, n=14 per cell, sd 42-52 mW -- a ~690 mW
# difference at ~13x the scatter, matching the v1 hand-run's 0.68 W. But the uncapped cell ran
# FIRST, straight after `set_power_state.sh 0 max`, so the effect is confounded with warm-up. The
# four capped cells being flat to within 29 mW argues against a cooling gradient, but does not
# settle it.
#
#   Gate for part 1: with the uncapped cell measured BOTH FIRST AND LAST, the capped cells must sit
#   >=300 mW below BOTH uncapped brackets. If instead the two brackets differ from each other by
#   more than 300 mW, the run is thermally dominated and tells us nothing.
#
#   Gate for part 2 (unchanged): a cap is a candidate only if d is unchanged against uncapped. The
#   screening rule is that one delay step from d=4 raises the arm-only E_succ floor 266 -> 370 J
#   against a whole-episode SoC budget of ~48 J, so no power saving buys back a step.
#
#   Gate for part 3 (unchanged): offlining is a candidate only if idle VDD_CPU_CV falls >50 mW,
#   which would mean cluster gating (CC7) was incomplete.
#
# The borrowed board is restored on EXIT, INT, TERM and HUP.
#
#   sudo bash bench/verify_knobs2.sh
set -uo pipefail
cd "$(dirname "$0")/.."

[ "$(id -u)" = 0 ] || { echo "needs root: sudo bash $0" >&2; exit 1; }

OUT=${OUT:-results/knob_verify2.csv}
UHOME=$(eval echo "~${SUDO_USER:-$USER}")
PY="$UHOME/lw310/bin/python"
CAP=/sys/kernel/nvpmodel_clk_cap/emc
LIVE=/sys/kernel/debug/clk/emc/clk_rate
HW=$(echo /sys/bus/i2c/drivers/ina3221/1-0040/hwmon/hwmon*)
ORIG_CAP=$(cat "$CAP")
NCPU=$(nproc --all)

[ -x "$PY" ] || { echo "no $PY" >&2; exit 1; }
[ -w "$CAP" ] || { echo "$CAP not writable" >&2; exit 1; }
[ -d "$HW" ] || { echo "no INA3221 hwmon at $HW" >&2; exit 1; }

# This script launches children that take /tmp/lw_gpu.lock, so it must not hold it (defect 1).
# Mutual exclusion rests on this check instead.
busy=$(pgrep -f 'bench/(run_grid|run_rail_grid|chunk_bench|run_overnight|emc_probe)|smolvlm_prefix_bench' \
       | grep -v "^$$\$" | head -1)
[ -n "$busy" ] && { echo "another GPU measurement is running (pid $busy)" >&2; exit 1; }

restore() {
  echo
  echo "=== restoring ==="
  echo "$ORIG_CAP" > "$CAP" 2>/dev/null && echo "  emc cap -> $(awk '{printf "%.0f", $1/1e6}' $CAP) MHz"
  for c in $(seq 1 $((NCPU - 1))); do
    [ -w /sys/devices/system/cpu/cpu$c/online ] && echo 1 > /sys/devices/system/cpu/cpu$c/online 2>/dev/null
  done
  echo "  cores online -> $(grep -c ^processor /proc/cpuinfo) of $NCPU"
  bash bench/set_power_state.sh restore || echo "  RESTORE FAILED -- check by hand" >&2
}
trap restore EXIT INT TERM HUP

: > /tmp/kv2_rows
# rails <seconds> <tag> -- mean and sd per rail, straight from the shunts. Immune to defect 3.
rails() {
  local secs=$1 tag=$2
  awk -v secs="$secs" -v tag="$tag" -v hw="$HW" -v out=/tmp/kv2_rows '
    BEGIN {
      n = secs * 2
      for (i = 0; i < n; i++) {
        for (r = 1; r <= 3; r++) {
          lf = hw "/in" r "_label"; vf = hw "/in" r "_input"; cf = hw "/curr" r "_input"
          getline lab < lf; close(lf)
          getline v   < vf; close(vf)
          getline c   < cf; close(cf)
          mw = v * c / 1000
          s[lab] += mw; q[lab] += mw * mw; k[lab]++
        }
        system("sleep 0.5")
      }
      for (lab in s) {
        m = s[lab] / k[lab]
        sd = (k[lab] > 1) ? sqrt((q[lab] / k[lab] - m * m) * k[lab] / (k[lab] - 1)) : 0
        printf "  %-18s %8.1f mW  (sd %5.1f, n=%d)\n", lab, m, sd, k[lab]
        printf "%s,%s,%.1f,%.1f,%d\n", tag, lab, m, sd, k[lab] >> out
      }
    }'
}

echo "####################  PART 1: does the EMC cap cut IDLE power?  ####################"
echo "bracketed: uncapped is measured first AND last, so warm-up cannot masquerade as the effect."
bash bench/set_power_state.sh 0 max >/dev/null && sleep 20   # settle well past the 1359 ms G3 figure
for MHZ in 3199 2133 1066 3199; do
  echo $((MHZ * 1000000)) > "$CAP"; sleep 8
  echo
  echo "---- cap $(awk '{printf "%.0f", $1/1e6}' $CAP) MHz, idle ----"
  rails 15 "idle_emc${MHZ}"
done
echo "$ORIG_CAP" > "$CAP"

echo
echo "####################  PART 2: what does each cap cost in LATENCY?  ####################"
echo "gate: a cap is a candidate only if d is unchanged against uncapped."
rm -f /tmp/kv2_prefix.csv
for MHZ in 3199 2133 1600 1331 1066; do
  echo $((MHZ * 1000000)) > "$CAP"; sleep 5
  echo
  echo "---- cap $MHZ MHz, under load ----"
  # Sample the live clock across the WHOLE run and take the max (defect 2).
  # Write the running max EVERY iteration. Round 2 of this script wrote it only after the loop
  # finished, and the loop is killed as soon as the bench exits -- so the file never appeared and
  # every cap printed "? MHz". A sampler that is going to be killed must checkpoint as it goes.
  echo 0 > /tmp/kv2_live_$MHZ
  ( hi=0; for _ in $(seq 240); do
      v=$(awk '{printf "%.0f", $1/1e6}' "$LIVE" 2>/dev/null || echo 0)
      if [ "${v:-0}" -gt "$hi" ] 2>/dev/null; then hi=$v; echo "$hi" > /tmp/kv2_live_$MHZ; fi
      sleep 0.25
    done ) &
  SAMPLER=$!
  # The child takes the lock; the parent does not hold it.
  sudo -u "${SUDO_USER:-$USER}" env HOME="$UHOME" "$PY" "$UHOME/smolvlm_prefix_bench.py" \
       --rounds 120 --out /tmp/kv2_prefix.csv 2>&1 | tail -2
  kill $SAMPLER 2>/dev/null; wait $SAMPLER 2>/dev/null
  echo "  peak LIVE emc seen: $(cat /tmp/kv2_live_$MHZ 2>/dev/null || echo '?') MHz"\
       "<- the cap applied only if this stops near $MHZ (and uncapped should reach ~3199)"
done
echo "$ORIG_CAP" > "$CAP"

echo
echo "####################  PART 3: core offlining, read off the shunts  ####################"
echo "gate: idle VDD_CPU_CV must fall >50 mW."
bash bench/set_power_state.sh 0 max >/dev/null && sleep 10
for KEEP in $NCPU 8 4 2; do
  for c in $(seq 1 $((NCPU - 1))); do
    want=0; [ "$c" -lt "$KEEP" ] && want=1
    [ -w /sys/devices/system/cpu/cpu$c/online ] && echo $want > /sys/devices/system/cpu/cpu$c/online 2>/dev/null
  done
  sleep 8
  echo
  echo "---- $(grep -c ^processor /proc/cpuinfo) of $NCPU cores online ----"
  rails 15 "cores$(grep -c ^processor /proc/cpuinfo)"
done

echo
echo "####################  verdict  ####################"
{ echo "tag,rail,mean_mw,sd_mw,n"; cat /tmp/kv2_rows; } > "$OUT"
awk -F, 'NR>1 && $2=="AGX_MODULE"{next} NR>1' "$OUT" >/dev/null
python3 - "$OUT" <<'PYEOF'
import csv, sys, collections
g = collections.defaultdict(dict)
for r in csv.DictReader(open(sys.argv[1])):
    g[r["tag"]][r["rail"]] = (float(r["mean_mw"]), float(r["sd_mw"]))
def mod(t):
    return sum(g[t][k][0] for k in ("VDD_GPU_SOC", "VDD_CPU_CV", "VIN_SYS_5V0") if k in g[t])

# Part 1 in FILE ORDER: the two uncapped brackets share a tag, so keying by tag would average
# them and destroy the very comparison the bracket exists for.
cells, cur = [], {}
for r in csv.DictReader(open(sys.argv[1])):
    if not r["tag"].startswith("idle_emc"):
        continue
    if cur and (r["rail"] in cur["rails"] or r["tag"] != cur["tag"]):
        cells.append(cur); cur = {}
    if not cur:
        cur = dict(tag=r["tag"], rails={})
    cur["rails"][r["rail"]] = float(r["mean_mw"])
if cur:
    cells.append(cur)
if cells:
    print("\n  PART 1 -- idle module power by cap, in run order:")
    for i, c in enumerate(cells):
        m = sum(c["rails"].get(k, 0) for k in ("VDD_GPU_SOC", "VDD_CPU_CV", "VIN_SYS_5V0"))
        print(f"    {i+1}. {c['tag']:<16} {m:8.1f} mW")
    unc = [sum(c["rails"].get(k, 0) for k in ("VDD_GPU_SOC", "VDD_CPU_CV", "VIN_SYS_5V0"))
           for c in cells if c["tag"] == "idle_emc3199"]
    cap = [sum(c["rails"].get(k, 0) for k in ("VDD_GPU_SOC", "VDD_CPU_CV", "VIN_SYS_5V0"))
           for c in cells if c["tag"] != "idle_emc3199"]
    if len(unc) >= 2 and cap:
        drift = abs(unc[0] - unc[-1])
        print(f"\n    uncapped bracket drift: {drift:.1f} mW"
              f"   {'-> THERMALLY DOMINATED, run tells us nothing' if drift > 300 else '-> drift is small, bracket is usable'}")
        margin = min(unc) - max(cap)
        print(f"    capped cells sit {margin:.1f} mW below the WORSE uncapped bracket"
              f"   {'-> CAP IS REAL' if margin > 300 else '-> below the 300 mW gate'}")

cores = sorted((t for t in g if t.startswith("cores")), key=lambda t: -int(t[5:]))
if cores:
    print("\n  PART 3 -- idle VDD_CPU_CV by cores online (hwmon, not tegrastats):")
    base = None
    for t in cores:
        v = g[t].get("VDD_CPU_CV", (float('nan'),))[0]
        if base is None: base = v
        print(f"    {t:<10} {v:8.1f} mW   delta {v - base:+8.1f} mW"
              f"{'   <- CANDIDATE' if base - v > 50 else ''}")
PYEOF
echo
echo "wrote $OUT. Board restore runs on exit."
