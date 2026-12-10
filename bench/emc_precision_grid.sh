#!/usr/bin/env bash
# E2: does the best MEMORY clock depend on the PRECISION the model runs at?
#
# WHY THIS IS THE EXPERIMENT. ActTune (arXiv:2610.08444) selects a per-call GPU operating point --
# core frequency and power cap -- conditioned on the predicted action. Section 3.4 states plainly
# that "Comparisons use the same memory frequency": the memory clock is held at the 1800 MHz
# reference throughout, and memory DVFS is never studied.
#
# That is the gap, and it is not an incidental one. ActTune's primary knob is per-layer PRECISION
# (W4A16 / W4A8 / W4A4), and precision IS a memory-traffic knob -- 4-bit weights move a quarter the
# bytes of 16-bit. So the operating point that is optimal at one precision moves the memory
# bottleneck relative to the compute bottleneck, which is exactly the condition under which the best
# memory clock changes. ActTune therefore couples precision to the core clock while holding fixed the
# clock that precision most directly acts on. If the optimum moves, their lookup table is leaving
# savings on the table by construction, and the size of what it leaves is what this script measures.
#
# WHY SmolVLA'S PREFIX IS THE RIGHT WORKLOAD. SmolVLA is a 500M SmolVLM2 prefix run once per chunk
# (memory-bandwidth-bound) plus a small action expert run K times (compute-bound). The prefix is the
# memory-bound half and `smolvlm_prefix_bench.py --dtype` switches it between float32 and float16,
# halving weight bytes. That is a 2x traffic change against ActTune's 4x, so it is a WEAKER lever
# than theirs -- any effect we see here is a lower bound on the effect at W4.
#
# WHY WE DO NOT REPLICATE THEIR QUANTIZATION. Their result needs OpenVLA-OFT / pi-0.5 checkpoints,
# INT4xINT4 Tensor Core kernels with INT32 accumulation, and AWQ calibration over 512 trajectories.
# The AGX has no environment with both CUDA torch and lerobot (checkpoint B6). We take their premise
# as arithmetic -- fewer bits move fewer bytes -- and test the knob they fixed.
#
# ------------------------------------------------------------------------------------------------
# PRE-STATED GATES. Written before the run, per the repo rule. The replicate floor on this board is
# 0.024 W and one INA3221 current LSB is 242 mW at 12.12 V, so nothing below ~250 mW on a single rail
# is a level.
#
#   G-a  THE COUPLING. The EMC cap minimising energy per prefix call (P_busy x L) differs between
#        float32 and float16 at the same GPU clock, OR the saving from capping differs between the
#        two precisions by more than 250 mW. Either way the optimum depends on precision, which is
#        what ActTune's fixed memory clock cannot express. This is the gate that decides whether
#        there is a paper here.
#   G-b  ZERO DELAY STEPS. Every capped cell must leave d = ceil(L/dt) unchanged against its
#        uncapped twin, at BOTH 20 Hz (dt=50 ms, LIBERO) and 30 Hz (dt=33.3 ms, the SO-100 rig). The
#        screening rule from the 2026-12-02 checkpoint is absolute: one step from d=4 raises the
#        arm-only E_succ floor above the reference, so no power saving on this board buys back a
#        step. A cap that costs a step is DISQUALIFIED whatever it saves.
#   G-c  DRIFT CONTROL. The uncapped cells are measured FIRST and LAST at each (dtype, clock). If
#        AGX_MODULE busy power drifts by more than 300 mW between the two brackets, that cell is VOID
#        -- thermal drift, not a cap effect. This is why round 1 of verify_knobs was re-run.
#
# A NEGATIVE G-a IS PUBLISHABLE AND SHOULD BE REPORTED AS SUCH: it would say the memory clock is a
# precision-independent constant offset, which justifies ActTune's choice to fix it and reduces our
# EMC result to the 670 mW free saving we already have. Do not re-run at a new clock hunting for a
# positive.
# ------------------------------------------------------------------------------------------------
#
# THE BORROWED BOARD. Restores on EXIT, INT, TERM and HUP: EMC cap to its original value, power
# state to MAXN with clocks unpinned, fan back to nvfancontrol.
#
#   sudo bash bench/emc_precision_grid.sh
set -uo pipefail
cd "$(dirname "$0")/.."

[ "$(id -u)" = 0 ] || { echo "needs root: sudo bash $0" >&2; exit 1; }

OUT=${OUT:-results/emc_precision.csv}
LAT=${LAT:-/tmp/e2_prefix.csv}
ROUNDS=${ROUNDS:-120}
BUSY_S=${BUSY_S:-22}      # 25 s steady state was the lesson from the retracted power table; the
IDLE_S=${IDLE_S:-12}      # prefix bench must outlast it, which ROUNDS=120 does.
UHOME=$(eval echo "~${SUDO_USER:-$USER}")
PY="$UHOME/lw310/bin/python"
[ -x "$PY" ] || { echo "no $PY; this runs on the AGX in the lw310 venv" >&2; exit 1; }

CAP=/sys/kernel/nvpmodel_clk_cap/emc
[ -w "$CAP" ] || { echo "$CAP not writable; is this the AGX?" >&2; exit 1; }
ORIG_CAP=$(cat "$CAP")

GPU_LOCK=/tmp/lw_gpu.lock
. bench/gpu_lock.sh
# The parent must NOT hold the lock: rail_split's load command takes it. Holding it here is the
# deadlock that invalidated every busy window in verify_knobs round 1.
if exec 9<"$GPU_LOCK" 2>/dev/null && flock -n 9; then
  exec 9<&-
else
  echo "another GPU measurement holds $GPU_LOCK; not starting." >&2; exit 1
fi

restore() {
  echo
  echo "=== restoring ==="
  echo "$ORIG_CAP" > "$CAP" 2>/dev/null && echo "  emc cap -> $(awk '{printf "%.0f", $1/1e6}' $CAP) MHz"
  bash bench/set_power_state.sh restore || echo "  RESTORE FAILED -- check mode/clocks/fan by hand" >&2
}
trap restore EXIT INT TERM HUP

cell() {   # cell <tag> <note> <dtype> <n_images>
  local tag=$1 note=$2 dt=$3 ni=$4
  local load="$PY $UHOME/smolvlm_prefix_bench.py --rounds $ROUNDS --dtype $dt --n-images $ni --out $LAT"
  sudo -u "${SUDO_USER:-$USER}" env HOME="$UHOME" "$PY" bench/rail_split.py \
    --idle-s "$IDLE_S" --busy-s "$BUSY_S" --tag "$tag" --note "$note" --out "$OUT" \
    --load-cmd "$load" || { echo "  rail_split FAILED for $tag" >&2; return 1; }
  # The prefix bench appends; its last row is this cell. Columns 9 and 14 are median latency and
  # d@20Hz (same positions verify_knobs2 reads).
  tail -1 "$LAT" | awk -F, -v t="$tag" \
    '{printf "  %-44s prefix_med=%8s ms  d@20Hz=%s  d@30Hz=%d\n", t, $9, $14, int(($9+33.32)/33.333)}'
}

echo "####################  E2: precision x memory clock  ####################"
echo "gates: G-a optimum moves with precision | G-b d unchanged | G-c drift < 300 mW"
echo "grid: dtype {float32,float16} x emc {3199,2133,665} x gpu {1300,408}, uncapped bracketed"
echo

for CLK in max 408; do
  TAG=$(bash bench/set_power_state.sh 0 "$CLK") || { echo "set_power_state failed" >&2; continue; }
  sleep 5
  for DT in float32 float16; do
    echo "---- $TAG  dtype=$DT ----"
    # Bracketed: uncapped, each cap, uncapped again. G-c compares the two uncapped cells.
    # 665, NOT 1066. The kernel snaps a request UP to the nearest valid DVFS point, and the only
    # points on this board are 204, 666, 2133 and 3199. The 2026-12-02 run asked for 1066 and got
    # 2133: its four emc1066 cells sit 8-136 mW from their emc2133 twins, all under the 250 mW
    # floor, so a third of that grid was a relabelled duplicate. 665 is the request that lands on
    # the 666 MHz point; 666 itself overshoots back to 2133.
    for MHZ in 3199 2133 665 3199; do
      echo "$((MHZ * 1000000))" > "$CAP"
      sleep 3
      readback=$(awk '{printf "%.0f", $1/1e6}' "$CAP")
      # Tag from the READ-BACK, never the request, and stop rather than relabel if the cap snapped
      # all the way to the uncapped ceiling -- that cell would duplicate the uncapped bracket.
      if [ "$readback" != "$MHZ" ]; then
        echo "  note: asked ${MHZ} MHz, kernel snapped to ${readback} MHz; tagging ${readback}" >&2
        if [ "$readback" = "$(awk '{printf "%.0f", $1/1e6}' <<< "$ORIG_CAP")" ]; then
          echo "  ERROR: snapped to the uncapped ceiling; this cell would duplicate the bracket" >&2
          continue
        fi
      fi
      cell "${TAG}_${DT}_emc${readback}" "E2 precision x emc, dtype=$DT cap=${readback}" "$DT" 2
    done
    echo "$ORIG_CAP" > "$CAP"
  done
done

echo
echo "####################  verdict  ####################"
sudo -u "${SUDO_USER:-$USER}" env HOME="$UHOME" python3 - "$OUT" "$LAT" <<'PYEOF'
"""Grade G-a, G-b and G-c from the two CSVs. stdlib only: the AGX python3 has no numpy."""
import csv, re, sys, collections

FLOOR_MW = 250.0   # one INA3221 LSB; nothing smaller is a level on a single rail.

power = collections.defaultdict(dict)
for r in csv.DictReader(open(sys.argv[1])):
    power[r["tag"]][(r["phase"], r["rail"])] = float(r["mean_mw"])

lat = {}
for r in csv.reader(open(sys.argv[2])):
    if len(r) > 13 and r[8] not in ("", "lat_med_ms"):
        try: lat[r[0]] = float(r[8])
        except ValueError: pass

cells = {}
for tag in power:
    m = re.match(r"(.+)_(float32|float16)_emc(\d+)$", tag)
    if not m: continue
    clk, dt, mhz = m.group(1), m.group(2), int(m.group(3))
    busy = power[tag].get(("busy", "AGX_MODULE"))
    if busy is None: continue
    cells.setdefault((clk, dt), {}).setdefault(mhz, []).append(busy)

print("\n  busy AGX_MODULE power and energy per prefix call:")
print(f"    {'clock':<18} {'dtype':<9} {'emc':>6} {'busy mW':>9} {'vs uncapped':>12}")
argmin = {}
for (clk, dt), caps in sorted(cells.items()):
    base = sum(caps.get(3199, [0])) / max(len(caps.get(3199, [1])), 1)
    best, best_mhz = None, None
    for mhz in sorted(caps, reverse=True):
        v = sum(caps[mhz]) / len(caps[mhz])
        n = f" (n={len(caps[mhz])})" if len(caps[mhz]) > 1 else ""
        print(f"    {clk:<18} {dt:<9} {mhz:>6} {v:>9.1f} {v - base:>+11.1f}{n}")
        if best is None or v < best: best, best_mhz = v, mhz
    argmin[(clk, dt)] = (best_mhz, best, base)

print("\n  G-c drift control (the two uncapped brackets at each cell):")
void = set()
for (clk, dt), caps in sorted(cells.items()):
    vals = caps.get(3199, [])
    if len(vals) < 2:
        print(f"    {clk} {dt}: only {len(vals)} uncapped bracket -- cannot grade drift")
        continue
    drift = abs(vals[-1] - vals[0])
    ok = drift <= 300
    if not ok: void.add((clk, dt))
    print(f"    {clk:<18} {dt:<9} {vals[0]:.1f} -> {vals[-1]:.1f} mW   drift {drift:>6.1f} mW   "
          f"{'ok' if ok else 'VOID -- thermal drift, not a cap effect'}")

print("\n  G-a THE COUPLING -- does the best EMC cap depend on precision?")
clocks = sorted({c for c, _ in argmin})
for clk in clocks:
    a, b = argmin.get((clk, "float32")), argmin.get((clk, "float16"))
    if not (a and b):
        print(f"    {clk}: incomplete"); continue
    if (clk, "float32") in void or (clk, "float16") in void:
        print(f"    {clk}: VOID on G-c, not graded"); continue
    sav32, sav16 = a[2] - a[1], b[2] - b[1]
    moved = a[0] != b[0]
    gap = abs(sav32 - sav16)
    print(f"    {clk}: float32 best cap {a[0]} (saves {sav32:.0f} mW), "
          f"float16 best cap {b[0]} (saves {sav16:.0f} mW)")
    if moved:
        print(f"      -> ARGMIN MOVES. G-a PASS: the optimal memory clock depends on precision.")
    elif gap > FLOOR_MW:
        print(f"      -> same argmin, but the saving differs by {gap:.0f} mW > {FLOOR_MW:.0f} mW "
              f"floor. G-a PASS on magnitude.")
    else:
        print(f"      -> same argmin, saving differs by only {gap:.0f} mW (< {FLOOR_MW:.0f} mW "
              f"floor). G-a FAIL: report that fixing the memory clock is justified.")

print("\n  G-b ZERO DELAY STEPS -- a cap that costs a step is disqualified whatever it saves:")
for (clk, dt) in sorted(argmin):
    rows = [(m, lat.get(f"{clk}_{dt}_emc{m}")) for m in (3199, 2133, 1066)]
    base_l = rows[0][1]
    if base_l is None:
        print(f"    {clk} {dt}: no uncapped latency recorded"); continue
    for mhz, L in rows[1:]:
        if L is None: continue
        d20b, d20 = -(-base_l // 50), -(-L // 50)
        d30b, d30 = -(-base_l // (1000 / 30)), -(-L // (1000 / 30))
        ok = d20 == d20b and d30 == d30b
        print(f"    {clk:<18} {dt:<9} emc{mhz:<5} L {base_l:.1f} -> {L:.1f} ms "
              f"({L - base_l:+.1f})  d20 {d20b:.0f}->{d20:.0f}  d30 {d30b:.0f}->{d30:.0f}  "
              f"{'PASS' if ok else 'DISQUALIFIED -- costs a delay step'}")
PYEOF
echo
echo "done. Board restore runs on exit."
