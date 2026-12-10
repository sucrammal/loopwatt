#!/bin/bash
# Login-node fixes (no GPU needed): CUDA compiler via conda, CuRobo build for A100 (sm_80),
# embodiment config paths, numpy pin for DP's numba.
module load conda >/dev/null 2>&1
eval "$(conda shell.bash hook)"
export CONDA_ENVS_PATH=$PROJECT/$USER/conda_envs CONDA_PKGS_DIRS=$PROJECT/$USER/conda_pkgs PIP_CACHE_DIR=$PROJECT/$USER/pip_cache
R=$PROJECT/$USER/RoboTwin
conda activate RoboTwin
command -v nvcc >/dev/null || conda install -y -c nvidia/label/cuda-12.1.1 cuda-nvcc cuda-cudart-dev cuda-libraries-dev
export CUDA_HOME=$CONDA_PREFIX
echo "nvcc: $(command -v nvcc)"; nvcc --version | tail -1
cd $R/envs/curobo && TORCH_CUDA_ARCH_LIST="8.0" MAX_JOBS=8 pip install -e . --no-build-isolation 2>&1 | tail -3
python -c "import curobo; print('CUROBO_OK')"
cd $R && echo n | python scripts/update_embodiment_config_path.py 2>&1 | tail -2
conda activate dp && pip install -q "numpy==1.23.5" && python -c "import numba, numpy; print('DP_ENV_OK', numpy.__version__)"
echo LOGIN_FIX_DONE
