#!/usr/bin/env bash
# Build TensorRT engines from export_onnx.py output (P1.5). Run on the Jetson.
# TensorRT picks kernels by timing them, so the clocks during the build matter: pin them first
# (sudo jetson_clocks) and they are recorded in build_<precision>.txt next to the engines.
#
# Usage: bash export/build_engines.sh <export dir> [fp16|fp32]
set -euo pipefail
DIR=$1
PREC=${2:-fp16}
TRTEXEC=/usr/src/tensorrt/bin/trtexec
FLAGS=""
[ "$PREC" = fp16 ] && FLAGS="--fp16"

INFO=$DIR/build_$PREC.txt
{
  echo "built: $(date -Iseconds)"
  echo "nvpmodel: $(nvpmodel -q 2>/dev/null | head -1)"
  echo "gpu_freq_hz: $(cat /sys/devices/platform/gpu.0/devfreq/*/cur_freq)"
  echo "tensorrt: $(dpkg-query -W -f='${Version}' tensorrt 2>/dev/null)"
  echo "flags: $FLAGS"
} > "$INFO"

for g in encoder unet; do
  echo "building ${g}_$PREC.plan ..."
  start=$(date +%s)
  "$TRTEXEC" --onnx="$DIR/$g.onnx" --saveEngine="$DIR/${g}_$PREC.plan" $FLAGS \
    --timingCacheFile="$DIR/timing_$PREC.cache" --skipInference > "$DIR/build_${g}_$PREC.log" 2>&1 ||
    { echo "build failed, see $DIR/build_${g}_$PREC.log"; tail -20 "$DIR/build_${g}_$PREC.log"; exit 1; }
  echo "${g}_build_s: $(( $(date +%s) - start ))" >> "$INFO"
done
cat "$INFO"
