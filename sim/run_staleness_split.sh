#!/usr/bin/env bash
# Validate the chunk sweep properly: is staleness ONE number, or do a constant lag and an open-loop
# ramp cost differently? Matched-pair design, all arms in one seed.
#
# WHAT THE FIRST SWEEP CLAIMED AND WHY IT IS NOT YET TRUSTWORTHY. `sim/run_chunk_sweep.sh` found
# that at equal mean chunk index, T_a=20 scored 74% where the T_a=10 delay curve predicted 48% --
# a +26 point gap, i.e. a long open-loop chunk appeared far cheaper than the same average staleness
# delivered as a constant lag. Three reasons that is not yet a result:
#
#   1. **Cross-seed.** The T_a cells ran at seed 4000; the reference delay curve was measured at
#      earlier seeds. The same (d=4, T_a=10) configuration read 34/50 at seed 4000 and 37/50 before,
#      so seed wobble alone is several points.
#   2. **One cell.** The whole claim rests on T_a=20 against an INTERPOLATED reference point (d=9
#      sits between measured d=8 and d=10), not against a measured cell.
#   3. **Possibly just flat.** T_a=5 scored 76% and T_a=20 scored 74%. If success is simply flat in
#      T_a over 5..20 then "open-loop is cheap" is really "T_a barely matters", which is a much
#      weaker claim and needs larger horizons to separate.
#
# THE FIX IS A MATCHED-PAIR DESIGN. A cell (d, T_a) executes chunk indices d..d+T_a-1, so its mean
# index -- how far ahead of its observation the average executed action was planned -- is
# d + (T_a-1)/2. Pairs below hold that mean index EQUAL and vary only how it is split between a
# constant lag (d) and an open-loop ramp (T_a). Both arms of every pair run in this script at one
# seed over the same 50 initial states, so the comparison is paired and the cross-seed confound is
# gone. No interpolation is used: every number is a measured cell.
#
#   pair  mean idx   long-ramp arm        long-lag arm
#   A       8.5      d=4,  T_a=10         d=6,  T_a=6
#   B      11.5      d=2,  T_a=20         d=7,  T_a=10
#   C      13.5      d=4,  T_a=20         d=9,  T_a=10     <- the cell that produced the +26 claim
#   D      18.5      d=4,  T_a=30         d=9,  T_a=20
#
# EVERY ARM IS STALL-FREE BY CONSTRUCTION. Stalls per chunk are max(0, d - T_a), and the first sweep's
# T_a=2 cell was discarded for exactly this reason (2 stalls/chunk, 36% success, uninterpretable).
# Every pair above satisfies d <= T_a, so no arm stalls and no arm is measuring the stall model.
# Every arm also satisfies the RTC constraint d + T_a <= chunk_size = 50, which is what killed
# T_a=50 in the first sweep.
#
# ------------------------------------------------------------------------------------------------
# PRE-STATED GATES, written before the run.
#
#   G-1  STALENESS IS NOT ONE NUMBER. In at least 2 of the 4 pairs the long-ramp arm beats the
#        long-lag arm by paired exact McNemar at p < 0.05. PASS means a constant lag and an
#        open-loop ramp are NOT interchangeable at equal mean index, and the mechanism to report is
#        that d withholds fresh observation from every action while (T_a-1)/2 is a ramp whose early
#        actions are nearly fresh. FAIL (no pair resolves) means mean staleness IS a sufficient
#        statistic, the first sweep's +26 was seed noise plus interpolation, and the two knobs
#        collapse to one -- which is a cleaner result for the paper and should be reported as such,
#        not re-run at another seed.
#   G-2  IS T_a FLAT ABOVE 5? d=4 at T_a=10 vs T_a=40, paired. If UNRESOLVED, success is flat in the
#        horizon across 10..40 and the honest claim is "the horizon is nearly free up to 2 s of
#        open-loop execution", not "a ramp is cheaper than a lag". If RESOLVED and declining, the
#        horizon has a real cost and pair D should show the largest gap.
#   G-3  REPLICATE. (d=4, T_a=10) at this fresh seed must land inside the Wilson interval of the two
#        prior measurements of the same configuration (34/50 and 37/50). If it does not, seed
#        variance is larger than this design assumes and every gate above is underpowered.
# ------------------------------------------------------------------------------------------------
#
# SEED 5000. Fresh: 1000/2000 are spent on spatial delay sweeps, 3000 on the second task, 4000 on
# the first chunk sweep. `episode_index` picks the init state, so all nine cells share the same 50
# initial states and every pairing in the gates is legitimate.
#
# COST. Nine cells x 50 episodes. Inference calls per 280-step episode run 7 (T_a=40) to 47
# (T_a=6), ~190 summed across the cells, so ~9.5k calls plus env stepping: budget 2-3 h.
#
#   bash sim/run_staleness_split.sh
set -euo pipefail
cd "$(dirname "$0")"

OUT=${OUT:-results/staleness_split.csv}
SUITE=${SUITE:-libero_spatial}
TASK=${TASK:-0}
EPISODES=${EPISODES:-50}
SEED=${SEED:-5000}
export LIBERO_CONFIG_PATH=.libero MUJOCO_GL=cgl PYTORCH_ENABLE_MPS_FALLBACK=1

# "<delay_ms> <T_a>" -- every pair at equal mean index, plus the T_a=40 arm for G-2.
CELLS=${CELLS:-"200 10|300 6|100 20|350 10|200 20|450 10|200 30|450 20|200 40"}

run() {   # run <delay_ms> <ta>
  local ms=$1 ta=$2
  local d=$((ms / 50))
  local stall=$(( d > ta ? d - ta : 0 ))
  local mean_idx; mean_idx=$(awk -v d="$d" -v t="$ta" 'BEGIN{printf "%.1f", d + (t-1)/2}')
  echo
  echo "=== $SUITE[$TASK]  d=$d (${ms}ms)  T_a=$ta  mean chunk index=$mean_idx  "\
"stalls/chunk=$stall  n=$EPISODES ==="
  [ "$stall" -gt 0 ] && echo "  WARNING: this arm stalls; it is not stall-free as the design requires." >&2
  [ $((d + ta)) -gt 50 ] && { echo "  SKIP: d+T_a=$((d + ta)) exceeds chunk_size 50 (RTC constraint)." >&2; return 0; }
  .venv/bin/python libero_rollout.py \
    --suite "$SUITE" --task-id "$TASK" --episodes "$EPISODES" --seed "$SEED" --out "$OUT" \
    --k 1 --ta "$ta" --async-delay "$ms" --rtc guided --rtc-schedule ZEROS
}

IFS='|' read -ra SPEC <<< "$CELLS"
for cell in "${SPEC[@]}"; do
  # shellcheck disable=SC2086
  run $cell
done

echo
echo "=== gates ==="
cd ..
sim/.venv/bin/python analysis/staleness_split.py "sim/$OUT" || \
  echo "analysis/staleness_split.py failed; raw rows are in sim/$OUT"
