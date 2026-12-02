#!/usr/bin/env bash
# H4, per phase: is the ARM's energy phase-dependent, and does staleness inflate it?
#
# `ActuatorEnergy` has accumulated `by_phase` since it was written and nothing ever passed it a
# phase, so every per-phase figure silently landed in the "" bucket. It is fed now.
#
# Why this matters more than the SoC knobs. The phase-aware controller's SoC ceiling is ~1% of
# board power, bounded two independent ways: the decoupling gap (1.0% AGX / 2.6% Nano) and switch
# latency against phase duration (a clock switch stabilises in 441 ms; grasp lasts 230 ms and
# transport 250 ms, so the phase ends before the clock settles). But the arm is not bounded by the
# SoC's 0.7 W dynamic range: E_act runs 122-431 J per episode against roughly 31 J of SoC energy
# over the same 3.85 s. If the arm's draw is phase-dependent AND the controller can influence it,
# the ceiling is set by the larger quantity, not the smaller one.
#
# Read the per-phase POWER (J/s), not the joules: phases differ 10x in duration. And read s_tau2
# before believing any of it -- the electrical model's quiescent term is proportional to time, so
# if it dominates then per-phase power is flat by construction and the result is an artifact of
# the constants rather than a measurement of the robot. s_tau2 is the I^2 R term H4 is actually
# about, and it is logged per phase for exactly that reason.
set -euo pipefail
cd "$(dirname "$0")"
OUT=${OUT:-results/phase_energy.csv}
export LIBERO_CONFIG_PATH=.libero MUJOCO_GL=cgl PYTORCH_ENABLE_MPS_FALLBACK=1
# d=0: the clean baseline, no delay anywhere. d=10: the edge of the flat region, to see whether
# staleness inflates the arm's energy as well as costing successes.
.venv/bin/python libero_rollout.py --k 1 --ta 10 --episodes 10 --seed 1000 --async-delay 0 --out "$OUT"
.venv/bin/python libero_rollout.py --k 1 --ta 10 --rtc guided --rtc-schedule ZEROS \
  --async-delay 500 --episodes 10 --seed 1000 --out "$OUT"
echo "done -> $OUT"
