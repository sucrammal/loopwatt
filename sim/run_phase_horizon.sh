#!/usr/bin/env bash
# Does a PHASE-CONDITIONED chunk horizon beat the best STATIC one?
#
# WHY THIS IS THE LAST KNOB WORTH TRYING. Every weight-space knob was a cliff (sparsity, 4-bit,
# GLUESTICK rank: see CLAUDE.md). The power state couples but is worth only -1.1% of E_succ, and
# needs 441 ms to settle. T_a is the one knob that is FREE to switch (it is an integer -- no clock
# settling, no reload) and that has a RESOLVED effect on E_succ: static T_a=20 beats T_a=10 by
# 62% -> 80% (paired p=0.0490) AND by 0.5005 -> 0.4409 J/step, i.e. -41.4% of E_succ. So the
# knob is real; the open question is whether varying it by phase beats pinning it.
#
# THE MECHANISM THAT PREDICTS A PHASE EFFECT. `reach` is 64.2% of the episode and cannot tolerate
# DELAY at all (0/10 at d=14, run_phase_delay.sh). But the staleness split proved a constant lag
# and an open-loop ramp are NOT the same thing (pairs B/C/D resolved, all favouring the ramp), and
# a long horizon is a ramp. So reach may well accept T_a=40 while refusing d=14 -- and reach is
# where almost all the energy is spent. If that holds, run a long horizon through reach and a
# short one through the precision phases, switching for free.
#
# WHY THE REFERENCE IS STATIC T_a=20 AND NOT T_a=10. 20 is the measured E_succ optimum (292 J vs
# 498 J at T_a=10). Beating T_a=10 would prove nothing we do not already know; the controller has
# to beat the best static setting or it is not worth building. `all` is static T_a=40, the other
# static option, which scores 68% -- so if reach@40 holds 80% while all@40 drops to 68%, the
# phase conditioning is what recovered it.
#
# NO DOSE, DELIBERATELY. `--dose` equalises how many AFFECTED CHUNKS each phase pays, which is the
# right control for a per-chunk sensitivity question. It is the wrong one here: at T_a=40 a whole
# 75-step episode is two chunks, so any useful dose covers the entire episode. And the thing being
# measured is a DEPLOYABLE POLICY ("switch on phase"), which has no dose. The confound the dose
# would have removed is stated instead: if a long horizon during reach slows progress, the episode
# spends longer in reach and receives more long chunks. That feedback is part of the policy being
# tested, not noise, but it means a FAIL cannot separate "reach dislikes long chunks" from
# "long chunks keep it in reach".
#
# ------------------------------------------------------------------------------------------------
# PRE-STATED GATES.
#   G-1  THE CONTROLLER IS FREE. reach@40 does not resolve worse than static T_a=20 (paired exact
#        McNemar p >= 0.05). PASS -> a long horizon over 64.2% of the episode costs no accuracy.
#   G-2  PHASE CONDITIONING IS WHAT BOUGHT IT. static T_a=40 (`all`) resolves worse than static
#        T_a=20 while reach@40 does not. PASS -> the gain is from conditioning, not from the
#        horizon alone. If `all` is also free, then T_a=40 is simply a better static setting and
#        NO CONTROLLER IS NEEDED -- report that, it is the cleaner result.
#   G-3  IT PAYS. E_succ of the winning cell beats static T_a=20's 292 J by more than the 0.024 W
#        replicate floor allows to be noise. Graded by analysis/phase_horizon_grade.py.
# ------------------------------------------------------------------------------------------------
#
#   bash sim/run_phase_horizon.sh
set -euo pipefail
cd "$(dirname "$0")"

OUT=${OUT:-results/phase_horizon.csv}
EPISODES=${EPISODES:-50}
SEED=${SEED:-9500}
TA_LO=${TA_LO:-20}
TA_HI=${TA_HI:-40}
DELAY=${DELAY:-200}
PHASE_LIST=${PHASE_LIST:-"none reach retreat all"}
export LIBERO_CONFIG_PATH=.libero MUJOCO_GL=cgl PYTORCH_ENABLE_MPS_FALLBACK=1

# shellcheck disable=SC2086
for PH in $PHASE_LIST; do
  echo
  echo "=== T_a=$TA_HI during '$PH', T_a=$TA_LO elsewhere  (d=$((DELAY / 50)), n=$EPISODES) ==="
  .venv/bin/python libero_rollout.py --k 1 --ta "$TA_LO" --rtc guided --rtc-schedule ZEROS \
    --async-delay "$DELAY" --phase-ta-hi "$PH" --ta-lo "$TA_LO" --ta-hi "$TA_HI" \
    --episodes "$EPISODES" --seed "$SEED" --out "$OUT"
done
echo
echo "done -> $OUT"
