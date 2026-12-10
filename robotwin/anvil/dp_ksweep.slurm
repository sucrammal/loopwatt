#!/bin/bash
#SBATCH -A cis261811-gpu
#SBATCH -p gpu
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH -t 12:00:00
#SBATCH -J lw-dp-ksweep
#SBATCH -o %x-%j.out
# Evaluate the trained DP at each K. K=100 is the trained DDPM schedule (LW_K unset).
TASK=${1:-stack_blocks_two}
KS=${KS:-"100 16 8 4 2 1"}
LW_ROOT=${LW_ROOT:-$PROJECT/$USER}; [ -d "$LW_ROOT/RoboTwin" ] || LW_ROOT=$HOME/lw
module load conda >/dev/null 2>&1
eval "$(conda shell.bash hook)"
export CONDA_ENVS_PATH=$PROJECT/$USER/conda_envs CONDA_PKGS_DIRS=$PROJECT/$USER/conda_pkgs PIP_CACHE_DIR=$PROJECT/$USER/pip_cache HF_HOME=$PROJECT/$USER/hf_cache
cd "$LW_ROOT/RoboTwin/XPolicyLab/policy/DP"
CKPT="demo_clean-${TASK}-aloha_agilex-joint-0"
for K in $KS; do
  if [ "$K" = 100 ]; then unset LW_K; else export LW_K=$K; fi
  echo "=== K=$K ==="
  bash eval.sh demo_clean "$TASK" "$CKPT" aloha_agilex joint 0 0 0 dp RoboTwin 2>&1 | tee "ksweep_${TASK}_K${K}.log"
done
