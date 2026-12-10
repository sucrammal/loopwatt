#!/bin/bash
#SBATCH -A cis261811-gpu
#SBATCH -p gpu-debug
#SBATCH --gpus-per-node=1
#SBATCH -t 00:15:00
#SBATCH -J lw-vulkan
#SBATCH -o %x-%j.out
# Gate: can SAPIEN render on an Anvil GPU node? RoboTwin is unusable here if not.
module load conda >/dev/null 2>&1
eval "$(conda shell.bash hook)"
export CONDA_ENVS_PATH=$PROJECT/$USER/conda_envs CONDA_PKGS_DIRS=$PROJECT/$USER/conda_pkgs PIP_CACHE_DIR=$PROJECT/$USER/pip_cache HF_HOME=$PROJECT/$USER/hf_cache
conda activate RoboTwin
nvidia-smi --query-gpu=name,driver_version --format=csv
ls /usr/share/vulkan/icd.d /etc/vulkan/icd.d 2>/dev/null
command -v vulkaninfo && vulkaninfo --summary 2>&1 | head -20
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
