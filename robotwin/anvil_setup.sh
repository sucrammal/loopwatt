#!/bin/bash
# One-time setup on an Anvil login node. Idempotent: safe to re-run.
set -eo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LW_ROOT=${LW_ROOT:-$PROJECT/$USER}          # $PROJECT is the allocation's shared space on Anvil
[ -d "$LW_ROOT" ] || LW_ROOT=$HOME/lw
mkdir -p "$LW_ROOT" && cd "$LW_ROOT"
module load conda >/dev/null 2>&1
eval "$(conda shell.bash hook)"
export CONDA_ENVS_PATH=$PROJECT/$USER/conda_envs CONDA_PKGS_DIRS=$PROJECT/$USER/conda_pkgs PIP_CACHE_DIR=$PROJECT/$USER/pip_cache HF_HOME=$PROJECT/$USER/hf_cache

if [ ! -d RoboTwin ]; then
  git clone --recurse-submodules https://github.com/RoboTwin-Platform/RoboTwin.git
fi
cd RoboTwin
git submodule update --init --recursive XPolicyLab

# Simulator env (Python 3.10, per RoboTwin docs)
if ! conda env list | grep -q '/RoboTwin$'; then conda create -y -n RoboTwin python=3.10; fi
conda activate RoboTwin
bash scripts/_install.sh || { echo "_install.sh failed; see doc 'Manual installation'"; exit 1; }
python scripts/update_embodiment_config_path.py || true
bash scripts/_download_assets.sh

# Demos: 50 clean episodes per task, pre-collected on the Hub
bash scripts/download_xpolicylab_data.sh stack_blocks_two stack_blocks_three

# Policy env for Diffusion Policy
if ! conda env list | grep -q '/dp$'; then conda create -y -n dp python=3.10; fi
conda activate dp
( cd XPolicyLab/policy/DP && bash install.sh )

# K override (see README)
python "$SCRIPT_DIR/lw_k_override.py" XPolicyLab/policy/DP/model.py
echo "SETUP_DONE in $LW_ROOT/RoboTwin"
