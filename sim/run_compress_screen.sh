#!/usr/bin/env bash
# SCREEN THE WEIGHT-SPACE KNOB: is compression the non-degenerate knob this project never found?
#
# WHY THIS IS THE LAST KNOB WORTH SCREENING. Every algorithmic knob tried so far changed cost
# without changing success, so the E_succ-optimal operating point never moved and H1 stayed
# unsupported:
#
#   K (flow steps)      +0.28% held-out accuracy      rectified flow straightens the path, so one
#                                                     Euler step already hits the conditional mean
#   T_a (horizon)       flat 10 -> 40, p=0.65         `analysis/staleness_split.py` G-2
#   demo multimodality  0/50 demos branch             `analysis/demo_branching.py`, both tasks
#
# Two papers point at the one knob class untried: WEIGHT SPACE. "Don't Run with Scissors" (ICLR
# 2026 sub. 21771) measures OpenVLA on LIBERO-Spatial at 85.2% dense and **0.0% at 50% 2:4
# sparsity**, and our own smoke test reproduces the collapse on SmolVLA (0/2 at 2:4, d=0, against
# a ~70-80% dense baseline). So the knob has roughly 85 points of dynamic range where K has 0.3.
#
# BUT A CLIFF IS NOT A KNOB. Dense=80% and 2:4=0% is two points; an operating-point framework needs
# INTERMEDIATE ones. The whole purpose of this screen is to find out whether the 80-to-0 fall is a
# RAMP we can sit partway down, or a CLIFF with nothing usable in between. That distinction decides
# whether the final experiment (sparsity x delay, for H1) is worth running at all.
#
# WHAT IS MEASURED AND WHAT IS NOT. Accuracy only, at d=0, so delay never confounds the knob.
# Unstructured sparsity and `--wbits` fake quantization buy NO energy on this hardware -- see
# sim/compress.py. The energy axis needs 2:4 sparse kernels (Ampere, so the AGX) or real int
# matmul, neither of which is wired. Claiming an energy saving from these cells would be wrong.
#
# -------------------------------------------------------------------------------------------------
# PRE-STATED GATES, written before the run.
#
#   G-A  NON-DEGENERATE. At least one compression cell lands strictly between 10% and 90% of the
#        dense success rate. PASS means the knob has a usable intermediate operating point and the
#        sparsity x delay experiment is on. FAIL means compression is a cliff: a kill switch, not a
#        dial, and the honest report is that LIBERO + SmolVLA admits no graded weight-space knob
#        either -- which, after K, T_a and demo multimodality, is a defensible negative result about
#        the BENCHMARK rather than about any one knob.
#   G-B  MONOTONE. Success is non-increasing as sparsity rises (ties allowed; n=20 gives a +/-20
#        point Wilson half-width so only large reversals count). A reversal larger than that would
#        mean the knob is not ordered and cannot index an operating-point frontier.
#   G-C  WHERE IS THE KNEE. Report the largest sparsity holding >= 50% of dense success. This is the
#        number a scheduler would actually use, and it is the one quantity "Don't Run with Scissors"
#        never reports -- their Table 2 has only the single 50% 2:4 point, so the shape of the
#        success-vs-sparsity curve between dense and collapse is unmeasured in the paper.
# -------------------------------------------------------------------------------------------------
#
# SEED 6000. Fresh: 1000/2000 spatial delay sweeps, 3000 second task, 4000 chunk sweep, 5000
# staleness split, 9000 the 2:4 smoke test. `episode_index` picks the init state, so all cells
# share the same 20 initial states and every cell-to-cell comparison is paired.
#
# COST. 10 cells x 20 episodes. A failure runs the full 280 steps (~20 s), a success exits early,
# so budget 50-70 min.
#
#   bash sim/run_compress_screen.sh
set -euo pipefail
cd "$(dirname "$0")"

OUT=${OUT:-results/compress_screen.csv}
SUITE=${SUITE:-libero_spatial}
TASK=${TASK:-0}
EPISODES=${EPISODES:-20}
SEED=${SEED:-6000}
export LIBERO_CONFIG_PATH=.libero MUJOCO_GL=cgl PYTORCH_ENABLE_MPS_FALLBACK=1

# "<sparsity> <wbits>" -- "-" means off. Dense first so a crash still leaves the reference.
CELLS=${CELLS:-"- -|0.1 -|0.2 -|0.3 -|0.4 -|0.5 -|2:4 -|- 8|- 6|- 4"}

run() {   # run <sparsity|-> <wbits|->
  local sp=$1 wb=$2
  local args=() label="dense"
  [ "$sp" != "-" ] && { args+=(--sparsity "$sp"); label="sparsity=$sp"; }
  [ "$wb" != "-" ] && { args+=(--wbits "$wb"); label="wbits=$wb"; }
  echo
  echo "=== $SUITE[$TASK]  $label  d=0  K=1  T_a=10  n=$EPISODES ==="
  .venv/bin/python libero_rollout.py \
    --suite "$SUITE" --task-id "$TASK" --episodes "$EPISODES" --seed "$SEED" --out "$OUT" \
    --k 1 --ta 10 --rtc guided --rtc-schedule ZEROS ${args[@]+"${args[@]}"}
}

IFS='|' read -ra SPEC <<< "$CELLS"
for cell in "${SPEC[@]}"; do
  # shellcheck disable=SC2086
  run $cell
done

echo
echo "=== gates ==="
cd ..
sim/.venv/bin/python analysis/compress_screen.py "sim/$OUT" || \
  echo "analysis/compress_screen.py failed; raw rows are in sim/$OUT"
