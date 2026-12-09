#!/usr/bin/env bash
# THE NON-DEGENERATE KNOB: GLUESTICK's correction rank, swept as an operating point.
#
# WHY THIS KNOB AND NOT ANOTHER. Four knobs have now been screened and found DEGENERATE -- they
# change cost without changing success, so the E_succ-optimal operating point never moves and H1
# has stayed unsupported all project:
#
#   K (flow steps)        +0.28% held-out            rectified flow straightens the path
#   T_a (horizon)         flat 10 -> 40, p=0.6476    analysis/staleness_split.py G-2
#   demo multimodality    0/50 demos branch          analysis/demo_branching.py, both tasks
#   resolution / depth    0/10 at d=0                accuracy-only loss, no usable point
#
# Weight-space compression has the OPPOSITE problem: too much range, possibly all in one step.
# "Don't Run with Scissors" (ICLR 2026 sub. 21771) measures OpenVLA on LIBERO-Spatial at 85.2%
# dense and 0.0% at 50% 2:4 sparsity, and our smoke test reproduces the collapse on SmolVLA. A
# cliff is not a knob. `sim/run_compress_screen.sh` asks whether raw sparsity has a usable middle.
#
# GLUESTICK'S RANK HAS A USABLE MIDDLE BY CONSTRUCTION. Their recovery method (Eq. 1-4) takes the
# gap matrix W_dense - W_pruned, keeps its top-r singular directions, and adds them back at
# inference as h(x) = W_pruned x + A(B^T x). So:
#
#   rank = 0            exactly the pruned model        (the 0% endpoint)
#   rank = min(d_in,d_out)  exactly the dense model     (the 85% endpoint)
#
# and accuracy is monotone in between, because truncated SVD is the best rank-r approximation in
# Frobenius norm (Eckart-Young). `sim/compress.py`'s self-check verifies all three facts: full rank
# reconstructs dense to 2e-06, rank 0 is bit-equal to pruned, and the residual falls monotonically
# (4.88 -> 2.07 -> 1.18 -> 0.00). That is a knob with a dial, not a switch.
#
# AND -- THIS IS THE PART THAT MAKES IT OURS -- ITS COST IS REAL ON THIS HARDWARE. Unstructured
# sparsity and fake quantization change no runtime cost in our harness, so they can only be
# accuracy knobs here. The GLUESTICK correction is a GENUINE extra matmul of O((d_in + d_out) * r)
# against the layer's O(d_in * d_out), so raising rank raises measured latency with no sparse-kernel
# work required. Rank therefore moves accuracy UP and latency UP together -- which is the
# precondition for an INTERIOR optimum on the energy-per-success frontier, and the first time any
# knob in this project has had one.
#
# WHAT THE PAPER LEAVES OPEN AND WE CAN CLOSE. They report a single rank (GLUESTICK-500) and no
# latency, no energy and no throughput anywhere in the paper -- power is cited (Han et al., 2016),
# never measured. So "which rank minimises energy per success" is unanswered by them and is exactly
# what this project's instrument computes.
#
# -------------------------------------------------------------------------------------------------
# PRE-STATED GATES, written before the run.
#
#   G-1  INTERPOLATES. Success is non-decreasing in rank (ties allowed; only reversals beyond the
#        +/-20 point Wilson half-width at n=20 count), AND at least one intermediate rank lands
#        strictly between the rank=0 rate and the dense rate. PASS means this is the project's first
#        non-degenerate algorithmic knob on LIBERO. FAIL in the "all ranks already dense" direction
#        means the correction is too cheap to be interesting; FAIL in the "all ranks still 0" means
#        even the dominant lost directions do not recover a VLA, which contradicts the paper on a
#        smaller model and is itself worth reporting.
#   G-2  COSTS LATENCY. Median inference latency rises monotonically with rank and the span from
#        rank=0 to the largest rank exceeds 10 ms, i.e. a fifth of one 50 ms control tick. PASS means
#        rank is a real cost knob here and not only an accuracy knob. FAIL means the correction is
#        free at these ranks, so the frontier has no interior optimum and the largest rank simply
#        wins -- report that, it is still a clean answer.
#   G-3  INTERIOR OPTIMUM (the one that decides H1). Composing E_succ from the measured latency of
#        each rank and the measured success-vs-delay curve, the E_succ-minimising rank is neither
#        the smallest nor the largest tested. PASS is the first interior optimum in the project:
#        an algorithmic knob whose best setting is a genuine trade, so joint tuning beats tuning
#        either axis alone and H1 is finally supported. Margins below the 0.024 W replicate floor
#        are reported as ties, per the standing rule to claim magnitude and never argmin.
# -------------------------------------------------------------------------------------------------
#
# SEED 7000. Fresh: 1000/2000 spatial delay, 3000 second task, 4000 chunk sweep, 5000 staleness
# split, 6000 compression screen, 9000 the 2:4 smoke test. All cells share the same 20 initial
# states, so every rank-to-rank comparison is paired.
#
# D=0 BY DESIGN. This measures the knob's own accuracy with delay removed, so the delay penalty is
# priced afterwards from the already-measured success-vs-delay curve rather than confounding the
# knob. The composition is a COMPOSITION and the grader labels it as one; the staleness split showed
# d and T_a are not separable at large d, so the same caution applies to reading G-3 as a prediction.
#
# COST. 6 cells x 20 episodes. rank=0 cells fail every episode and so run the full 280 steps (~20 s
# each); recovered cells exit early. Budget 45-70 min. The SVD is a one-time load cost: randomized
# SVD over 526 layers, roughly 30-60 s per cell before the first episode.
#
#   bash sim/run_gluestick_sweep.sh
set -euo pipefail
cd "$(dirname "$0")"

OUT=${OUT:-results/gluestick_sweep.csv}
SUITE=${SUITE:-libero_spatial}
TASK=${TASK:-0}
EPISODES=${EPISODES:-20}
SEED=${SEED:-7000}
SPARSITY=${SPARSITY:-2:4}
export LIBERO_CONFIG_PATH=.libero MUJOCO_GL=cgl PYTORCH_ENABLE_MPS_FALLBACK=1

# Ranks, plus a dense cell for the upper endpoint. Geometric so the knee is found wherever it sits.
RANKS=${RANKS:-"dense 0 8 32 128 512"}

run() {   # run <rank|dense>
  local r=$1
  local args=() label="dense (reference)"
  [ "$r" != "dense" ] && { args+=(--sparsity "$SPARSITY" --rank "$r"); label="$SPARSITY rank=$r"; }
  echo
  echo "=== $SUITE[$TASK]  $label  d=0  K=1  T_a=10  n=$EPISODES ==="
  .venv/bin/python libero_rollout.py \
    --suite "$SUITE" --task-id "$TASK" --episodes "$EPISODES" --seed "$SEED" --out "$OUT" \
    --k 1 --ta 10 --rtc guided --rtc-schedule ZEROS ${args[@]+"${args[@]}"}
}

for r in $RANKS; do run "$r"; done

echo
echo "=== gates ==="
cd ..
sim/.venv/bin/python analysis/gluestick_sweep.py "sim/$OUT" || \
  echo "analysis/gluestick_sweep.py failed; raw rows are in sim/$OUT"
