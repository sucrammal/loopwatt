#!/usr/bin/env bash
# Does the success-vs-delay curve's SHAPE generalise off libero_spatial[0]?
#
# WHY THIS IS THE LAST-MILE EXPERIMENT. Every success number in the project comes from one task
# (`libero_spatial[0]`, B3 in the 2026-12-02 checkpoint). The success curve is the load-bearing
# input to `E_succ`: it is what turns a clock choice into a failure rate, and therefore what makes
# H4's misranking a result rather than an arithmetic identity. A reviewer gets to ask whether the
# knee at d=4 is a property of async VLA control or a property of one bowl on one plate. Nothing
# else we can run without the borrowed board or the absent INA260 rig answers that.
#
# WHY A DIFFERENT SUITE AND NOT A SIBLING TASK. libero_spatial varies only object placement, so
# spatial[1] shares the scene, the objects and the motion primitive with spatial[0] -- it would test
# the seed, not the claim. libero_object swaps the manipulated objects outright, which is the
# cheapest genuinely different distribution the same checkpoint covers. `HuggingFaceVLA/smolvla_libero`
# is fine-tuned on all four suites, so no retraining is needed; the smoke test below is what proves
# that rather than assuming it.
#
# PRE-STATED GATES (written before the run, per the repo rule). The claim under test is the SHAPE,
# not the level -- a different task may sit at a different absolute success rate and the curve can
# still generalise:
#   G-a  FLAT KNEE:     d=2 vs d=4 paired exact McNemar p > 0.05  (no resolved loss over the first
#                       200 ms, which is what licences spending latency up to d=4)
#   G-b  COLLAPSE:      d=4 vs d=12 paired exact McNemar p < 0.05, d=12 lower
#   G-c  USABLE LEVEL:  d=4 success >= 20/50, else the task is too hard for the paired tests above
#                       to have power and the cell says nothing either way
# Failing G-a is the interesting outcome, not the bad one: it would mean the knee moves with the
# task, and then `E_succ` needs a success curve per task and the single-curve frontier in
# `analysis/e_succ_frontier.py` is not transportable. Say so rather than re-running at a new seed.
#
# d IS SET BY LATENCY, NOT CHOSEN. LIBERO is 20 Hz, so dt = 50 ms and d = ceil(L/50). The four cells
# are the four points that matter on the measured AGX frontier: d=2 (`MAXN_gpu1300_emccap2133`,
# 96.2 ms), d=4 (`MAXN_gpu408`, 178.2 ms -- the recommended operating point), d=8 and d=12 (past the
# knee, where the n=50 spatial curve reads 52% and 22%).
#
# SEED 3000. Fresh: seeds 1000 and 2000 are spent on spatial. `episode_index` picks the init state,
# so the seed redraws only the policy's sampling noise and all four cells share the same 50 initial
# states -- which is what makes the paired McNemar in the gates legitimate.
#
#   bash sim/run_second_task.sh              # libero_object task 0
#   SUITE=libero_goal TASK=0 bash sim/run_second_task.sh
set -euo pipefail
cd "$(dirname "$0")"

OUT=${OUT:-results/second_task.csv}
SUITE=${SUITE:-libero_object}
TASK=${TASK:-0}
EPISODES=${EPISODES:-50}
SEED=${SEED:-3000}
export LIBERO_CONFIG_PATH=.libero MUJOCO_GL=cgl PYTORCH_ENABLE_MPS_FALLBACK=1

run() {   # run <episodes> <out> <delay-ms>
  .venv/bin/python libero_rollout.py \
    --suite "$SUITE" --task-id "$TASK" --episodes "$1" --seed "$SEED" --out "$2" \
    --k 1 --ta 10 --async-delay "$3" --rtc guided --rtc-schedule ZEROS
}

# Smoke test first: 2 episodes to a throwaway file. A suite the checkpoint does not cover, or a
# missing LIBERO asset, fails here in a minute instead of silently burning an hour.
echo "=== smoke test: $SUITE[$TASK], 2 episodes ==="
run 2 /tmp/lw_second_smoke.csv 200
echo "smoke test passed."

for DELAY in 100 200 400 600; do
  echo
  echo "=== $SUITE[$TASK]  delay ${DELAY}ms  d=$((DELAY / 50))  n=$EPISODES ==="
  run "$EPISODES" "$OUT" "$DELAY"
done

echo
echo "=== gates ==="
.venv/bin/python - "$OUT" "$SUITE" "$TASK" <<'PY'
import collections, csv, sys
from math import comb

rows = [r for r in csv.DictReader(open(sys.argv[1]))
        if r["suite"] == sys.argv[2] and r["task_id"] == sys.argv[3]
        and r["k"] == "1" and r["ta"] == "10" and r["rtc"] == "guided"]
cells = collections.defaultdict(dict)
for r in rows:
    cells[int(r["d"])][int(r["episode"])] = int(r["success"])

def mcnemar(a, b):
    """Exact paired test over the episodes both cells ran. Returns (p, a_only, b_only, n)."""
    eps = sorted(set(cells[a]) & set(cells[b]))
    ab = sum(1 for e in eps if cells[a][e] and not cells[b][e])
    ba = sum(1 for e in eps if cells[b][e] and not cells[a][e])
    n, k = ab + ba, min(ab, ba)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return p, ab, ba, len(eps)

print(f"  {sys.argv[2]}[{sys.argv[3]}], aligned time base, K=1, T_a=10")
for d in sorted(cells):
    v = cells[d]
    print(f"    d={d:<3} {sum(v.values()):>3}/{len(v)}  ({100 * sum(v.values()) / len(v):.0f}%)")

# spatial[0] reference, n=50, for the shape comparison. From analysis/e_succ_frontier.py.
print("\n  spatial[0] reference: d=2 38/50  d=4 37/50  d=8 26/50  d=12 11/50")

print("\n  gates:")
if 4 in cells:
    s4 = sum(cells[4].values())
    print(f"    G-c usable level   d=4 {s4}/{len(cells[4])}  "
          f"{'PASS' if s4 >= 20 else 'FAIL -- paired tests below have no power'}")
if 2 in cells and 4 in cells:
    p, ab, ba, n = mcnemar(2, 4)
    print(f"    G-a flat knee      d=2 vs d=4  paired n={n}  {ab}-{ba} discordant  p={p:.4f}  "
          f"{'PASS (knee transports)' if p > 0.05 else 'FAIL -- the knee MOVES with the task'}")
if 4 in cells and 12 in cells:
    p, ab, ba, n = mcnemar(4, 12)
    lower = sum(cells[12].values()) < sum(cells[4].values())
    print(f"    G-b collapse       d=4 vs d=12 paired n={n}  {ab}-{ba} discordant  p={p:.4f}  "
          f"{'PASS' if p < 0.05 and lower else 'FAIL'}")
PY
