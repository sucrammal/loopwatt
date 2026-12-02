#!/usr/bin/env bash
# Headline experiment: the async time base, at the Orin Nano's measured operating point.
#
# WHY THIS IS THE HEADLINE. The Nano runs SmolVLA fp32 at L=448.3 ms with the GPU already at its
# max clock, so d = ceil(448.3/50) = 10 at LIBERO's 20 Hz. That is exactly the delay at which the
# naive async time base scores 0/10 and the aligned one scores 6/10. The Nano is therefore the
# board where getting the time base right decides whether the policy works at all, rather than
# merely costing accuracy.
#
# WHAT "NAIVE" AND "ALIGNED" MEAN. A chunk computed from obs(s) does not land until s+d. The
# action meant for step s+d is chunk index d, not index 0. Executing index 0 replays an action
# intended for d steps ago. `--rtc off` (QueuedPolicy) does that -- it is the naive time base, and
# it is what the first staleness sweep measured. `--rtc guided --rtc-schedule ZEROS` (RtcPolicy)
# executes indices d..d+T_a-1 instead. ZEROS was verified bit-exact against plain sampling at K=1
# (`verify_zeros.py`, max abs diff 0.000e+00 over 20 frozen observations), so cell C differs from
# cell B in the INDEX ONLY -- no guidance, no extra compute, no retrain. That is the whole point:
# the fix is free.
#
# SEED 2000, NOT 1000. The existing aligned/naive tables were run at seed 1000. Re-running that
# seed tests the harness, not the finding. `episode_index` selects the init state, so a new seed
# keeps the same 20 initial conditions and redraws the policy's sampling noise -- an independent
# replicate of the same comparison. If the effect survives a seed it has never seen, it is real.
#
# PRE-STATED GATE (written before the run, per the repo rule):
#   B (naive, d=10)   <= 2/20
#   C (aligned, d=10) >= 9/20
#   C vs B exact McNemar on paired discordant episodes, p < 0.05
# A (sync, d=0) is the ceiling, not a gate -- it bounds how much of the gap alignment can recover.
set -euo pipefail
cd "$(dirname "$0")"

OUT=${OUT:-results/headline.csv}
EPISODES=${EPISODES:-20}
SEED=${SEED:-2000}
export LIBERO_CONFIG_PATH=.libero MUJOCO_GL=cgl PYTORCH_ENABLE_MPS_FALLBACK=1

run() {
  echo "=== rollout $* ==="
  .venv/bin/python libero_rollout.py --episodes "$EPISODES" --seed "$SEED" --out "$OUT" \
    --k 1 --ta 10 "$@"
}

# A: no delay. The ceiling.
run --async-delay off --rtc off

# B: Nano's d=10, naive time base. What an unaligned async engine gets on that board.
run --async-delay 500 --rtc off

# C: Nano's d=10, aligned time base. Same delay, same policy, same seeds, index d instead of 0.
run --async-delay 500 --rtc guided --rtc-schedule ZEROS

echo
echo "=== headline ==="
.venv/bin/python - "$OUT" <<'PY'
import collections, csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
rows = [r for r in rows if r["ta"] == "10" and r["k"] == "1" and r["cameras"] == "both"]
cells = collections.defaultdict(dict)
for r in rows:
    name = {("off", "off"): "A sync d=0", ("500", "off"): "B naive d=10",
            ("500", "guided"): "C aligned d=10"}.get((r["async_mode"], r["rtc"]))
    if name:
        cells[name][int(r["episode"])] = int(r["success"])
for n in sorted(cells):
    v = cells[n]
    print(f"  {n:<16} {sum(v.values())}/{len(v)}")
b, c = cells.get("B naive d=10", {}), cells.get("C aligned d=10", {})
eps = sorted(set(b) & set(c))
cb = sum(1 for e in eps if c[e] and not b[e])
bc = sum(1 for e in eps if b[e] and not c[e])
print(f"  paired n={len(eps)}  C-only wins={cb}  B-only wins={bc}")
if cb + bc:
    from math import comb
    n, k = cb + bc, min(cb, bc)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    print(f"  exact McNemar p={p:.4f}")
PY
