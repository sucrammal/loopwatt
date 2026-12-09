#!/usr/bin/env bash
# Second seed for d=0 vs d=2. The kernel recommendation turns on this and nothing else.
#
# WHY IT IS NOT ALREADY SETTLED. Seed 11000, n=50 paired: d=0 42/50 (84%) against d=2 38/50 (76%),
# 2-6 discordant, p=0.2891. The pre-stated gate read that as PASS -- "d=0 is not better, so d=2 is
# at the accuracy ceiling" -- and the gate is satisfied as written. But the POINT ESTIMATE is +8.0
# points for d=0, and this project measured its own resolution floor: a 14-point gap went unresolved
# at n=50 (analysis/ta_harden.py, p=0.1185) and resolved only at n=100. So p=0.2891 on 8 points
# means UNDERPOWERED, and accepting the gate's verdict here would be exactly the error that the B4
# audit was written to catch.
#
# WHAT IT DECIDES. The compute-side budget was priced at 3.1% of E_succ on the assumption that
# faster inference buys no success -- which is what justified "do not write a sparsity or int8
# kernel". Pricing both branches at the operating point:
#     +8 points is noise  -> free compute (L->0, reaching d=1) is worth  -2.3% of E_succ
#     +8 points is real   -> free compute is worth                      -22.0% of E_succ
# A tenfold difference in the value of every kernel, quantization and engine effort, resting on one
# unresolved contrast. That is worth 35 minutes.
#
# Seed 14000, so the discordant counts pool with seed 11000's the way analysis/ta_harden.py pools
# across seeds: pairing stays inside each seed, only the discordants combine.
#
# PRE-STATED GATE.
#   Pooled over 100 paired episodes, exact binomial on the combined discordants:
#     p >= 0.05  -> d=2 IS at the accuracy ceiling. Faster inference buys energy only, the 3.1%
#                   figure stands, and "do not write a kernel" is defensible.
#     p <  0.05  -> d=0 resolves better. Sub-50 ms inference buys SUCCESS, free compute is worth
#                   ~22% rather than ~3%, and kernel work moves from "not worth it" to the largest
#                   remaining item on the hardware side. The 3.1% ceiling must be withdrawn.
set -euo pipefail
cd "$(dirname "$0")"
EPISODES=${EPISODES:-50}
SEED=${SEED:-14000}
export LIBERO_CONFIG_PATH=.libero MUJOCO_GL=cgl PYTORCH_ENABLE_MPS_FALLBACK=1
for MS in 0 100; do
  echo
  echo "=== libero_spatial[0] delay ${MS}ms (d=$((MS / 50))), T_a=20, n=$EPISODES, seed $SEED ==="
  .venv/bin/python libero_rollout.py --suite libero_spatial --task-id 0 \
    --k 1 --ta 20 --rtc guided --rtc-schedule ZEROS --async-delay "$MS" \
    --episodes "$EPISODES" --seed "$SEED" --out results/d0_seed2.csv
done
echo "done -> results/d0_seed2.csv"
