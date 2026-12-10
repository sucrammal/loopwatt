#!/usr/bin/env bash
# Chain the Nano phases unattended. Each phase waits for the GPU to be free, because all three
# contend for it and overlapping them would corrupt every latency number in all three.
#
#   phase 2  steady-state rails          ~15 min   fixes the short-window power defect
#   phase 3a build the TRT expert engine ~20-60 min  can OOM on an 8 GB board
#   phase 3b trt_fp16_expert sweep       ~75 min   like-for-like with the AGX operating point
#
# Phase 1 (native sweep) is assumed already running or done; this waits it out first.
#   nohup bash jetson/nano_overnight.sh > /tmp/nano_overnight.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
ENV=${ENV:-/data/venvs/loopwatt}
PY="$ENV/bin/python"
ENGDIR=export/engines/smolvla_expert_2cam
export HF_HOME=/data/hf
say() { echo; echo "===== $(date +%H:%M:%S)  $* ====="; }

wait_for_gpu() {
  while pgrep -f 'lw_vla_sweep_nano.sh|run_rail_grid_nano.sh|smolvla_feasibility.py' >/dev/null; do
    sleep 60
  done
  sleep 10
}

say "waiting for phase 1 to finish"
wait_for_gpu
say "PHASE 2: steady-state rails"
echo "$NANO_PW" | sudo -S -p "" env HF_HOME=/data/hf bash bench/run_rail_grid_nano.sh \
  || echo "PHASE 2 FAILED" >&2
wait_for_gpu

say "PHASE 3a: export the action expert to ONNX"
if [ ! -f "$ENGDIR/expert_fp16.plan" ]; then
  "$PY" export/export_smolvla_expert.py --cams 2 --out "$ENGDIR" || { echo "EXPORT FAILED" >&2; exit 1; }
  say "PHASE 3a: build the TensorRT engine (fp16)"
  /usr/src/tensorrt/bin/trtexec --onnx="$ENGDIR/expert.onnx" \
      --saveEngine="$ENGDIR/expert_fp16.plan" --fp16 --skipInference \
      || { echo "TRTEXEC FAILED -- native results still stand" >&2; exit 1; }
else
  say "PHASE 3a: engine already present, skipping"
fi

say "PHASE 3b: trt_fp16_expert sweep"
wait_for_gpu
echo "$NANO_PW" | sudo -S -p "" env HF_HOME=/data/hf REPS=3 ENGINE_DIR="$ENGDIR" \
  OUT=results/smolvla_feasibility_nano.csv bash jetson/lw_vla_sweep_nano.sh \
  || echo "PHASE 3b FAILED" >&2

say "ALL PHASES DONE"
ls -la results/smolvla_feasibility_nano.csv results/rail_split_nano_steady.csv 2>/dev/null
