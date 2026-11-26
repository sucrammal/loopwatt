#!/usr/bin/env bash
# Sweep 5: RTC guidance tested where it can actually help.
#
# Sweep 4 settled deadline-vs-staleness, and it is STALENESS. The test that decides it runs
# backwards and is unambiguous:
#
#   d=5,  T_a=4   -> 7/10   d > T_a, so the arm stalls every chunk. BEST cell in the sweep.
#   d=14, T_a=20  -> 0/10   d <= T_a, no stalls at all, 280 steps. Dead.
#   d=20, T_a=20  -> 0/10   no stalls. Dead.
#
# Stalls cost almost nothing; acting on an observation more than ~10 steps old is fatal. The
# deadline `L <= T_a * dt` is therefore NOT the binding constraint in sim, and the aligned delay
# budget is about 500 ms (d=10), five times what the naive-indexing sweep reported.
#
# That makes delay tolerance the knob family, and it means our one test of RTC's guidance was run
# in the only regime where guidance could not possibly help. Every LINEAR/EXP cell so far sat at
# d=7, where plain aligned chunking already scores 7/10 -- there was nothing left to fix, so the
# guidance could only do harm, and it did (7/10 ZEROS vs 2/10 LINEAR/10 vs 0/10 LINEAR/30).
#
# The regime where guidance has something to do is d >= 14, where ZEROS scores 0/10. RTC's authors
# report their method working at delays above 30% of chunk duration; d=14 is 700 ms against a 2.5 s
# chunk, i.e. 28%, just inside that. K is swept because guidance acts DURING flow integration and
# at K=1 there is one Euler step for the correction to act on -- the one cell with a prior is
# K=5 + LINEAR, which scored 6/10 at d=7 where K=1 + LINEAR scored 2/10.
#
# All cells use T_a=20 so that d <= T_a and no stalls confound the comparison, and d + T_a <= 50.
set -euo pipefail
cd "$(dirname "$0")"

OUT=${OUT:-results/delay_tolerance.csv}
EPISODES=${EPISODES:-10}
SEED=${SEED:-1000}
export LIBERO_CONFIG_PATH=.libero MUJOCO_GL=cgl PYTORCH_ENABLE_MPS_FALLBACK=1

run() {
  echo "=== rollout $* ==="
  .venv/bin/python libero_rollout.py --episodes "$EPISODES" --seed "$SEED" --out "$OUT" \
    --rtc guided --ta 20 "$@"
}

# d=14 (700 ms). ZEROS is the 0/10 control already measured in results/deadline_vs_staleness.csv.
run --k 5 --rtc-schedule LINEAR --async-delay 700   # guidance plus the steps it needs
run --k 1 --rtc-schedule LINEAR --async-delay 700   # does it need the steps?
run --k 5 --rtc-schedule EXP    --async-delay 700   # sharper falloff
run --k 5 --rtc-schedule LINEAR --rtc-weight 3 --async-delay 700   # gentler pull

# d=20 (1000 ms), only worth running if d=14 moved at all.
run --k 5 --rtc-schedule LINEAR --async-delay 1000

echo "done -> $OUT"
