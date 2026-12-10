#!/usr/bin/env bash
# Three Nano follow-ups, serial because they all want the GPU.
#
# A) steady-state rails for the 4 states phase 2 skipped. The grader refuses gpu918/816/714/510
#    for short-window power, and gpu918 is the fastest native state, so the one cell most worth
#    quoting is currently unquotable.
# B) thermal drift. Every latency number in this project comes from a <=15 s window. Nobody has
#    asked whether the Nano holds that for a 30 min episode, which is the only question a
#    deployment cares about. A drift past 50 ms moves d and silently changes the success rate.
# C) EMC clock. The AGX's canonical state is MAXN_gpu1300_emccap2133 -- the memory cap earned its
#    way into the name. The Nano sweep never varied EMC, and with the prefix now 95% of latency
#    the encoder is likely bandwidth-bound, so this is the knob most likely to still pay.
set -uo pipefail
cd "$(dirname "$0")/.."
ENV=${ENV:-/data/venvs/loopwatt}; PY="$ENV/bin/python"
export HF_HOME=/data/hf
RUNAS=${SUDO_USER:-shawnkat}; UHOME=$(getent passwd "$RUNAS" | cut -d: -f6)
AS="sudo -u $RUNAS env HOME=$UHOME HF_HOME=/data/hf"
say() { echo; echo "===== $(date +%H:%M:%S)  $* ====="; }
restore() { bash bench/set_power_state.sh 2 >/dev/null 2>&1 || true; }
trap restore EXIT INT TERM HUP

say "A: steady-state rails, the 4 states phase 2 skipped"
for g in 918 816 714 510; do
  tag=$(bash bench/set_power_state.sh 2 "$g") || continue
  sleep 5
  $AS "$PY" bench/rail_split.py --board orin_nano --idle-s 25 --busy-s 25 \
      --load-cmd "$PY analysis/smolvla_feasibility.py --load-seconds 60 --load-run chunk_k1 --cams 2 --steps 1" \
      --tag "$tag" --out results/rail_split_nano_steady.csv \
      --note "nano steady-state, SmolVLA K=1 load, fill-in" || echo "rails failed $tag" >&2
done

say "B: thermal drift, 35 min at the TRT operating point"
# Reuses the sweep's own measurement path rather than a second copy of the model setup --
# duplicating that is how the dynamo-export bug got in. rep carries elapsed minutes.
tag=$(bash bench/set_power_state.sh 2 1020)
sleep 5
$AS flock /tmp/lw_gpu.lock "$PY" analysis/smolvla_feasibility.py \
    --tag "$tag" --board orin_nano --steps 1 --cams 2 --iters 15 --warmup 3 \
    --engine-dir export/engines/smolvla_expert_2cam --repeat-minutes 35 \
    --out results/nano_thermal_drift.csv || echo "thermal failed" >&2

say "C: EMC clock sweep at a fixed GPU clock"
# set_power_state.sh takes the memory clock through EMC_MHZ, in MHz, not as an argument.
# The Nano's ceiling read 3199 MHz with 204 MHz live, so the governor is scaling it already.
for emc in 3199 2133 1600 1066; do
  tag=$(EMC_MHZ=$emc bash bench/set_power_state.sh 2 1020) || { echo "emc $emc not settable" >&2; continue; }
  sleep 4
  $AS flock /tmp/lw_gpu.lock "$PY" analysis/smolvla_feasibility.py \
      --tag "$tag" --board orin_nano --rep 1 --steps 1 --cams 2 --iters 15 --warmup 3 \
      --out results/smolvla_emc_nano.csv || echo "emc bench failed $tag" >&2
done

say "ALL FOLLOW-UPS DONE"
