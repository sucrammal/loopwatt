#!/bin/bash
#SBATCH -A cis261811-gpu
#SBATCH -p gpu
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH -t 06:00:00
#SBATCH -J lw-dp-train
#SBATCH -o %x-%j.out
# Train RoboTwin's Diffusion Policy baseline on one task from the 50 clean demos.
TASK=${1:-stack_blocks_two}
LW_ROOT=${LW_ROOT:-$PROJECT/$USER}; [ -d "$LW_ROOT/RoboTwin" ] || LW_ROOT=$HOME/lw
module load conda >/dev/null 2>&1
eval "$(conda shell.bash hook)"
export CONDA_ENVS_PATH=$PROJECT/$USER/conda_envs CONDA_PKGS_DIRS=$PROJECT/$USER/conda_pkgs PIP_CACHE_DIR=$PROJECT/$USER/pip_cache HF_HOME=$PROJECT/$USER/hf_cache
# Render gate first, so a node that cannot run SAPIEN fails in seconds, not after training.
conda activate RoboTwin
python - <<'PY' || { echo "RENDER_FAILED"; exit 1; }
import sapien, numpy as np
scene = sapien.Scene(); scene.add_ground(0)
cam = scene.add_camera("c", 128, 128, 1.0, 0.01, 10); cam.set_pose(sapien.Pose([-1, 0, 1]))
scene.update_render(); cam.take_picture()
print("RENDER_OK", float(np.asarray(cam.get_picture("Color")).mean()))
PY
conda activate dp
cd "$LW_ROOT/RoboTwin/XPolicyLab/policy/DP"
export WANDB_MODE=offline
bash process_data.sh demo_clean "$TASK" aloha_agilex joint 50
bash train.sh demo_clean "$TASK" aloha_agilex joint 0 0
