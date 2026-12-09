#!/usr/bin/env bash
# Re-measure power per state with STEADY-STATE windows, so the E_succ optimum can be settled.
#
# WHY THIS RUN EXISTS. `analysis/e_succ_frontier.py` picks the energy-optimal AGX state by composing
# the n=50 success-vs-delay curve with the latency and power in `results/smolvla_feasibility.csv`.
# The sensitivity check says the 41% misranking against watts-tuning is robust (41/41/42% under a
# 1.0x/1.8x/3.0x rescale of SoC energy) but the WINNING STATE is not: above ~1.8x it moves from
# `MAXN_gpu1300_emccap2133` at d=2 to `MAXN_gpu408` at d=4.
#
# And that file's power columns are not steady-state. Its `window_s` is 1.5-2.1 s, which at MAXN
# catches the devfreq ramp (the GPU idles at 306 MHz and runs to 1300 under load), and its
# `idle_AGX_MODULE_mW` reads 9028-9047 mW where a 20 s window reads 7036. `set_power_state.sh`'s own
# header records the same 7.0 -> 9.8 W jump from pinning clocks, which is the likeliest explanation.
# So the rescale factor that decides the optimum is exactly the unmeasured quantity.
#
# This sweep measures each competing state for 25 s idle and the tail of a ~50 s load, per rail.
#
# STATES. Only the four that actually compete for the optimum, not the whole grid:
#   MAXN/max    the current recommendation's clock (L=96-99 ms, d=2)
#   MAXN/612    between the two candidates
#   MAXN/408    the x1.8 optimum (L=178 ms, d=4)
#   MODE_50W/408  what watts-tuning picks (L=238 ms, d=5, 62% success) -- measured so the 41% can
#                 be restated on steady-state power rather than inherited
#
# THE BORROWED BOARD. Restores on EXIT, INT, TERM and HUP -- mode 0, clocks unpinned, fan back to
# nvfancontrol -- per README.md's borrowing rule. HUP matters: if the SSH session drops mid-sweep
# the board must still come back. `jetson_clocks` is never used (it pins EMC and CPU too, and
# inflates the idle floor, which is one of the things being measured).
#
# EMC caps are NOT swept here. `bench/emc_probe.sh` has to establish a cap method that verifies
# under load first; at idle the EMC clock sits at its minimum whatever the cap, so a cap cannot be
# confirmed from a readback alone. Run that first.
#
#   sudo bash bench/run_rail_grid.sh            # ~8 minutes
set -uo pipefail
cd "$(dirname "$0")/.."

[ "$(id -u)" = 0 ] || { echo "needs root: sudo bash $0" >&2; exit 1; }

OUT=${OUT:-results/rail_split.csv}
UHOME=$(eval echo "~${SUDO_USER:-$USER}")
PY="$UHOME/lw310/bin/python"
[ -x "$PY" ] || { echo "no $PY; this runs on the AGX in the lw310 venv" >&2; exit 1; }
LOAD="$PY $UHOME/smolvlm_prefix_bench.py --rounds 230 --out /tmp/rail_grid_prefix.csv"

restore() {
  echo
  echo "=== restoring the board ==="
  bash bench/set_power_state.sh restore || echo "RESTORE FAILED -- check mode/clocks/fan by hand" >&2
}
trap restore EXIT INT TERM HUP

# This sweep deliberately does NOT hold /tmp/lw_gpu.lock: the load command it launches takes the
# lock itself, so holding it here would deadlock against the child. Mutual exclusion therefore
# rests on this pgrep check plus the other scripts' checks, which is why `run_rail_grid` had to be
# added to emc_probe.sh's pattern -- without it, a root EMC probe would have run straight into the
# middle of this sweep and contaminated both.
busy=$(pgrep -f 'bench/(run_grid|run_rail_grid|chunk_bench|run_overnight|emc_probe)' | grep -v "^$$\$" | head -1)
if [ -n "$busy" ]; then
  echo "another board measurement is running (pid $busy); not starting" >&2
  exit 1
fi

# MAXN_gpu306 was never in this list, which is why its energy is still an inherited 1.15x
# scaling of a short window. Override to measure one cell: STATES="0 306"
STATES=${STATES:-"0 max|0 612|0 408|3 408"}
IFS="|" read -ra _STATES <<< "$STATES"
for state in "${_STATES[@]}"; do
  # shellcheck disable=SC2086
  set -- $state
  echo
  echo "################ mode $1, gpu $2 ################"
  tag=$(bash bench/set_power_state.sh "$1" "$2") || { echo "set_power_state failed; skipping" >&2; continue; }
  echo "tag=$tag"
  # Let the mode settle past the 1359 ms stabilisation measured in G3 before sampling anything.
  sleep 5
  # Run as the invoking user: the venv, the HF cache and the results file all belong to them, and
  # root-owned files in results/ would break the next non-root run.
  sudo -u "${SUDO_USER:-$USER}" env HOME="$UHOME" "$PY" bench/rail_split.py \
      --idle-s 25 --busy-s 25 --load-cmd "$LOAD" --tag "$tag" --out "$OUT" \
      --note "steady-state re-measure, 2026-12-01" || echo "rail_split failed for $tag" >&2
done

echo
echo "=== done. Re-run the frontier against the new table: ==="
echo "    python3 analysis/e_succ_frontier.py"
