#!/bin/bash
#SBATCH -A cis261811-gpu
#SBATCH -p gpu-debug
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH -t 00:30:00
#SBATCH -J lw-fix
#SBATCH -o %x-%j.out
# Finish what the login node could not: build CuRobo (needs CUDA/nvcc, only on GPU nodes),
# set embodiment config paths, pin numpy for DP's numba, then the render gate.
module load conda >/dev/null 2>&1
eval "$(conda shell.bash hook)"
export CONDA_ENVS_PATH=$PROJECT/$USER/conda_envs CONDA_PKGS_DIRS=$PROJECT/$USER/conda_pkgs PIP_CACHE_DIR=$PROJECT/$USER/pip_cache
R=$PROJECT/$USER/RoboTwin
conda activate RoboTwin
module load modtree/gpu >/dev/null 2>&1 && module load cuda/12.1 >/dev/null 2>&1 || module load cuda >/dev/null 2>&1
if ! command -v nvcc >/dev/null; then
  echo "no cuda module; installing cuda-toolkit 12.1 into the env"
  conda install -y -c nvidia/label/cuda-12.1.1 cuda-toolkit >/dev/null
fi
export CUDA_HOME=${CUDA_HOME:-$(dirname $(dirname $(command -v nvcc)))}
echo "nvcc: $(command -v nvcc)  CUDA_HOME=$CUDA_HOME"; nvcc --version | tail -1
nvidia-smi --query-gpu=name,driver_version --format=csv
cd $R/envs/curobo && TORCH_CUDA_ARCH_LIST="8.0" pip install -e . --no-build-isolation 2>&1 | tail -3
cd $R && echo n | python scripts/update_embodiment_config_path.py 2>&1 | tail -3
python -c "import curobo; print('CUROBO_OK', curobo.__file__)"
python - <<'PY'
import sapien, numpy as np
scene = sapien.Scene()
scene.add_ground(0)
cam = scene.add_camera("c", 128, 128, 1.0, 0.01, 10)
cam.set_pose(sapien.Pose([-1, 0, 1]))
scene.update_render(); cam.take_picture()
img = cam.get_picture("Color")
print("RENDER_OK", img.shape, float(np.asarray(img).mean()))
PY
conda activate dp && pip install -q "numpy==1.23.5" 2>&1 | tail -1
python -c "import numba, numpy, torch; print('DP_ENV_OK', numpy.__version__, numba.__version__, torch.__version__, torch.cuda.is_available())"
