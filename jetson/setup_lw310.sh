#!/usr/bin/env bash
# GPU PyTorch + LeRobot policy code on Jetson AGX Orin, JetPack 6.0 (L4T R36.3, CUDA 12.2).
#
# Why a separate Python 3.10 env: NVIDIA's JetPack 6.0 GPU torch wheel is cp310 only, while LeRobot
# requires Python >= 3.12. The recording env (~/lerobot/.venv, 3.12, CPU torch) is left untouched;
# this env is only for benchmarks and inference. See jetson/README.md.
#
# Prereq (sudo, run once): sudo apt install nvidia-jetpack   # CUDA 12.2, cuDNN 8.9, TensorRT 8.6
# Usage: bash jetson/setup_lw310.sh  (from the loopwatt repo root, on the Jetson)
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
ENV=$HOME/lw310
LEROBOT=$HOME/lerobot                 # existing clone, pinned to the commit below
LEROBOT_COMMIT=53feaef3
TORCH_WHL=torch-2.4.0a0+07cecf4168.nv24.05.14710581-cp310-cp310-linux_aarch64.whl
TORCH_URL=https://developer.download.nvidia.com/compute/redist/jp/v60/pytorch/$TORCH_WHL

[ "$(git -C "$LEROBOT" rev-parse --short=8 HEAD)" = "$LEROBOT_COMMIT" ] ||
  { echo "~/lerobot is not at $LEROBOT_COMMIT; the patch was made against that commit"; exit 1; }

python3.10 -m venv "$ENV"
. "$ENV/bin/activate"
pip install -U pip

# 1. NVIDIA's torch build. Pinned so no later install can replace it with a CPU-only wheel.
[ -f "/tmp/$TORCH_WHL" ] || wget -q -O "/tmp/$TORCH_WHL" "$TORCH_URL"
printf 'torch==2.4.0a0+07cecf4168.nv24.05.14710581\nnumpy<2\n' > "$ENV/constraints.txt"
pip install -c "$ENV/constraints.txt" "numpy<2" "/tmp/$TORCH_WHL"

# 2. torchvision built from source against that torch (PyPI wheels don't match its ABI). ~20 min.
if ! python -c "import torchvision" 2>/dev/null; then
  pip install ninja wheel "setuptools<70"
  [ -d "$HOME/torchvision_src" ] ||
    git clone --depth 1 --branch v0.18.1 https://github.com/pytorch/vision "$HOME/torchvision_src"
  (cd "$HOME/torchvision_src" &&
    BUILD_VERSION=0.18.1 TORCH_CUDA_ARCH_LIST=8.7 MAX_JOBS=8 CUDA_HOME=/usr/local/cuda python setup.py bdist_wheel)
  pip install --no-deps "$HOME"/torchvision_src/dist/torchvision-0.18.1-*.whl
fi

# 3. Policy dependencies. diffusers 0.33.1: newest that works with torch 2.4 (0.41 needs torch.accelerator).
pip install -c "$ENV/constraints.txt" einops "draccus>=0.11.6,<0.12" "huggingface-hub>=1.6,<2" safetensors \
  "diffusers==0.33.1" packaging termcolor tqdm "gymnasium>=1.1.1,<2" pillow filelock fsspec httpx requests \
  typing_extensions

# 4. LeRobot source copy + Python 3.10 patch (syntax/typing only, plus policies/__init__.py importing
#    only ACT and Diffusion). Model code is unchanged.
rm -rf "$ENV/src/lerobot"
mkdir -p "$ENV/src"
cp -r "$LEROBOT/src/lerobot" "$ENV/src/"
patch -p1 -d "$ENV/src/lerobot" < "$REPO/jetson/lerobot_py310.patch"
echo "$ENV/src" > "$ENV/lib/python3.10/site-packages/lerobot_src.pth"

# 5. TensorRT (P1.5): system TensorRT 8.6 Python bindings (from nvidia-jetpack) linked into the env, plus onnx.
SP="$ENV/lib/python3.10/site-packages"
for d in tensorrt tensorrt-8.6.2.dist-info; do ln -sfn "/usr/lib/python3.10/dist-packages/$d" "$SP/$d"; done
pip install -c "$ENV/constraints.txt" "onnx==1.16.2"

# 6. Check.
python - <<'EOF'
import tensorrt, torch, torchvision
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy  # noqa: F401
assert torch.cuda.is_available(), "CUDA not available"
print("torch", torch.__version__, "| torchvision", torchvision.__version__, "| tensorrt", tensorrt.__version__, "|", torch.cuda.get_device_name(0))
print("lw310 ready")
EOF
