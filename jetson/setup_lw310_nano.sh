#!/usr/bin/env bash
# GPU PyTorch + LeRobot policy code on the Jetson Orin Nano Super dev kit,
# JetPack 6.2.1 (L4T R36.4.4, CUDA 12.6, TensorRT 10.3). Nano counterpart of setup_lw310.sh.
#
# Same idea as the AGX env (Python 3.10, LeRobot @ 53feaef3 + lerobot_py310.patch, diffusers 0.33.1),
# with these differences:
#   - torch/torchvision come from the Jetson AI Lab jp6/cu126 index, not NVIDIA's JP6.0 wheel, and
#     torchvision is not built from source. So torch differs from the AGX (2.4 there).
#   - Those wheels need cuDSS 0.x (libcudss.so.0), which JetPack 6.2 does not ship. Install it once:
#       wget https://developer.download.nvidia.com/compute/cudss/redist/libcudss/linux-aarch64/libcudss-linux-aarch64-0.7.1.4_cuda12-archive.tar.xz
#       tar xf libcudss-linux-aarch64-0.7.1.4_cuda12-archive.tar.xz
#       sudo cp -a libcudss-linux-aarch64-0.7.1.4_cuda12-archive/lib/libcudss* /usr/local/cuda/lib64/ && sudo ldconfig
#   - The env is created with --system-site-packages, so JetPack's TensorRT 10.3 Python bindings are
#     visible without the symlinks the AGX script makes.
#   - Everything lives on the NVMe at /data (the SD card writes at ~8 MB/s).
#
# Prereqs (sudo, once): sudo apt install nvidia-jetpack python3.10-venv ; cuDSS as above.
# Usage (from the loopwatt repo root, on the Nano):  bash jetson/setup_lw310_nano.sh
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
ENV=${ENV:-/data/venvs/loopwatt}
LEROBOT=${LEROBOT:-/data/lerobot}          # clone of huggingface/lerobot, checked out at the commit below
LEROBOT_COMMIT=53feaef3
INDEX=https://pypi.jetson-ai-lab.io/jp6/cu126

[ "$(git -C "$LEROBOT" rev-parse --short=8 HEAD)" = "$LEROBOT_COMMIT" ] ||
  { echo "$LEROBOT is not at $LEROBOT_COMMIT; the patch was made against that commit"; exit 1; }

[ -d "$ENV" ] || python3.10 -m venv --system-site-packages "$ENV"
. "$ENV/bin/activate"
pip install -U pip

# 1. Jetson GPU torch + torchvision. Skipped if a CUDA-enabled torch is already in the env.
if ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  pip install --force-reinstall torch torchvision --index-url "$INDEX"
fi
python -c "import torch; assert torch.cuda.is_available(), 'torch has no CUDA (missing libcudss.so.0? see header)'"

# Pin whatever torch/torchvision are now installed, so no later install can swap in a CPU wheel.
pip freeze | grep -E '^(torch|torchvision)==' > "$ENV/constraints.txt"
echo "pinned:"; cat "$ENV/constraints.txt"

# 2. Policy dependencies, same pins as the AGX (diffusers 0.33.1 keeps the model code identical).
pip install -c "$ENV/constraints.txt" einops "draccus>=0.11.6,<0.12" "huggingface-hub>=1.6,<2" safetensors \
  "diffusers==0.33.1" packaging termcolor tqdm "gymnasium>=1.1.1,<2" pillow filelock fsspec httpx requests \
  typing_extensions

# 3. LeRobot source copy + Python 3.10 patch (syntax/typing only; model code unchanged).
rm -rf "$ENV/src/lerobot"
mkdir -p "$ENV/src"
cp -r "$LEROBOT/src/lerobot" "$ENV/src/"
patch -p1 -d "$ENV/src/lerobot" < "$REPO/jetson/lerobot_py310.patch"
echo "$ENV/src" > "$ENV/lib/python3.10/site-packages/lerobot_src.pth"

# 4. ONNX (TensorRT itself comes from the system site-packages).
pip install -c "$ENV/constraints.txt" "onnx==1.16.2"

# 5. Arm-driving deps and the rest of the py3.10 port (jetson/README.md, "Running a policy on the arm").
#    pip's OpenCV, not JetPack's: JetPack's cv2 has no V4L2 and ignores capture width/FOURCC.
# pandas is listed explicitly: with --system-site-packages, deepdiff would otherwise import Ubuntu's
# pandas, which is compiled against the system numpy 1.21 and dies on the env's newer numpy.
pip install -c "$ENV/constraints.txt" opencv-python feetech-servo-sdk pyserial deepdiff datasets av pandas
# py310_fix.py hardcodes ~/lw310/src/lerobot; point ~/lw310 at this env so the AGX docs' paths work here too.
[ -e "$HOME/lw310" ] || ln -s "$ENV" "$HOME/lw310"
python "$REPO/jetson/py310_fix.py"

# 6. Check.
python - <<'EOF'
import tensorrt, torch, torchvision
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy  # noqa: F401
assert torch.cuda.is_available(), "CUDA not available"
print("torch", torch.__version__, "| torchvision", torchvision.__version__, "| tensorrt", tensorrt.__version__, "|", torch.cuda.get_device_name(0))
print("lw310 (nano) ready")
EOF
