set -x
apt-get install -y -qq cuda-nvcc-12-6 cuda-cudart-dev-12-6 cuda-cccl-12-6 libcublas-dev-12-6 libcusparse-dev-12-6 libcusolver-dev-12-6 libcurand-dev-12-6 cuda-nvrtc-dev-12-6 cuda-nvtx-12-6 cuda-profiler-api-12-6
export CUDA_HOME=/usr/local/cuda-12.6 PATH=/usr/local/cuda-12.6/bin:$PATH TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=8
source /workspace/rt/bin/activate
nvcc --version | tail -2
cd /workspace/RoboTwin/envs
[ -d curobo ] || git clone --branch v0.7.8 --depth 1 https://github.com/NVlabs/curobo.git
cd curobo && python -m pip install -e . --no-build-isolation && python -m pip install warp-lang==1.12.0 setuptools==69.5.1
python -c "import curobo, envs" 2>&1 | tail -1
cd /workspace/RoboTwin && python -c "from envs.robot.planner import CuroboPlanner; print('CUROBO_OK')"
echo CUROBO_DONE
