#!/usr/bin/env bash
# Experiment 2: the per-phase delay sweep with the DOSE EQUALISED.
#
# run_phase_delay.sh gave reach 0/10, place 6/10, grasp 9/10, transport 9/10 -- but the exposure
# was wildly unequal and partly circular. A high delay during reach prevents the grasp, so the
# episode never leaves reach and accumulates 18.6 high-delay chunks; place saw 1.6; grasp was
# dosed in only 2 of 10 episodes and transport in 5, because those phases (4.6 and 5.0 steps) are
# shorter than one 10-step chunk. Their 9/10 therefore means "barely tested", not "tolerant", and
# no phase has yet been shown to tolerate delay at all.
#
# Here every phase gets exactly TWO high-delay chunk launches and the low delay everywhere else,
# so the cells differ in WHERE the stale chunks land rather than HOW MANY there are. `chunk_d`
# still records what was actually applied, so a cell that could not take its dose is visible.
#
# Gate, pre-stated: the phase result stands if reach still collapses at dose=2 while at least one
# other phase holds near the `none` control, with non-overlapping Wilson intervals between them.
# If every phase looks the same at equal dose, the earlier asymmetry was exposure and the
# phase-dependence claim is withdrawn.
set -euo pipefail
cd "$(dirname "$0")"
OUT=${OUT:-results/phase_dose.csv}
export LIBERO_CONFIG_PATH=.libero MUJOCO_GL=cgl PYTORCH_ENABLE_MPS_FALLBACK=1
for PH in none all reach grasp transport place; do
  echo "=== phase-hi=$PH dose=2 ==="
  .venv/bin/python libero_rollout.py --k 1 --ta 10 --rtc guided --rtc-schedule ZEROS \
    --phase-hi "$PH" --dose 2 --d-lo 100 --d-hi 700 --episodes 10 --seed 1000 --out "$OUT"
done
echo "done -> $OUT"
