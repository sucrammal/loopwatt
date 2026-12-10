#!/bin/bash
# LoopWatt: Beat Block Hammer K=10 and native (100-step DDPM) evals from the saved checkpoint.
# setup -> restore patched DP + BBH checkpoint from HF -> evals -> upload -> terminate pod.
# Status lines: /workspace/queue_status.txt

LOG=/workspace/queue_status.txt
st(){ echo "$(date -u +%m-%dT%H:%M:%SZ) $*" >> "$LOG"; }
export HF_HUB_ENABLE_HF_TRANSFER=0 UV_LINK_MODE=copy
RT=/workspace/RoboTwin
DPDIR=$RT/XPolicyLab/policy/DP
HM_REPO=loopwatt/robotwin-dp-handover-mic
BBH_REPO=loopwatt/robotwin-dp-beat-block-hammer
BBH_CK=demo_clean-beat_block_hammer-aloha_agilex-joint-0
WATCHDOG_H=${WATCHDOG_H:-7}
HFPY=/workspace/hfcli/bin/python

kill_pod(){ runpodctl remove pod "$RUNPOD_POD_ID" >> /workspace/term.log 2>&1 || runpodctl stop pod "$RUNPOD_POD_ID" >> /workspace/term.log 2>&1; }

# hard cap on spend: remove the pod after WATCHDOG_H hours no matter what
( sleep $((WATCHDOG_H*3600)); st WATCHDOG_TERMINATING; kill_pod ) &

finish(){ # finish <label> <grace_minutes>
  cd /workspace
  tar -czf /workspace/bbh_k10_native_logs.tgz queue_status.txt eval_*.log 2>/dev/null
  $HFPY -c "
from huggingface_hub import HfApi; a=HfApi()
a.upload_file(path_or_fileobj='/workspace/queue_status.txt', path_in_repo='bbh_k10_native_status.txt', repo_id='$BBH_REPO')
a.upload_file(path_or_fileobj='/workspace/bbh_k10_native_logs.tgz', path_in_repo='bbh_k10_native_logs.tgz', repo_id='$BBH_REPO')
print('ok')" >> /workspace/hf_upload.log 2>&1 && st LOGS_UPLOADED || st LOGS_UPLOAD_FAIL
  st "FINISH $1; terminating pod in $2 min"
  sleep $(( $2 * 60 ))
  st TERMINATING
  kill_pod
}
fail(){ st "SETUP_FAIL $1"; finish "fail_$1" 20; exit 1; }

st QUEUE_START

# ------------------------------------------------------------------ setup
if [ ! -f /workspace/.setup_done ]; then
  st SETUP_START
  command -v uv >/dev/null 2>&1 || python3 -m pip install -q uv || fail uv
  cd /workspace
  [ -d RoboTwin ] || git clone -q https://github.com/RoboTwin-Platform/RoboTwin.git || fail clone
  cd $RT && git checkout -q 1170211 && git submodule update --init --recursive XPolicyLab || fail checkout

  # simulator env
  [ -d /workspace/rt ] || uv venv -q --seed -p 3.10 /workspace/rt
  source /workspace/rt/bin/activate
  uv pip install -q -r scripts/requirements.txt && uv pip install -q -e XPolicyLab && uv pip install -q setuptools==69.5.1 || fail rt_env
  SAP=$(python -m pip show sapien | grep Location | awk '{print $2}')/sapien
  sed -i -E 's/("r")(\))( as)/\1, encoding="utf-8") as/g' $SAP/wrapper/urdf_loader.py
  MP=$(python -m pip show mplib | grep Location | awk '{print $2}')/mplib
  sed -i -E 's/(if np.linalg.norm\(delta_twist\) < 1e-4 )(or collide )(or not within_joint_limit:)/\1\3/g' $MP/planner.py
  st SETUP rt_env_ok

  # curobo with CUDA 12.6 (pod ships CUDA 13; torch is cu121)
  apt-get update -qq >/dev/null; apt-get install -y -qq cuda-nvcc-12-6 cuda-cudart-dev-12-6 cuda-cccl-12-6 libcublas-dev-12-6 libcusparse-dev-12-6 libcusolver-dev-12-6 libcurand-dev-12-6 cuda-nvrtc-dev-12-6 cuda-nvtx-12-6 cuda-profiler-api-12-6 vulkan-tools ninja-build >/dev/null
  ( export CUDA_HOME=/usr/local/cuda-12.6 PATH=/usr/local/cuda-12.6/bin:$PATH TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=8
    cd $RT/envs && ( [ -d curobo ] || git clone -q --branch v0.7.8 --depth 1 https://github.com/NVlabs/curobo.git ) && cd curobo && python -m pip install -q -e . --no-build-isolation && python -m pip install -q warp-lang==1.12.0 setuptools==69.5.1 )

  # assets
  [ -d assets/embodiments ] || bash scripts/_download_assets.sh > /workspace/assets.log 2>&1 < /dev/null
  [ -d assets/embodiments ] || fail assets
  python -c "from envs.robot.planner import CuroboPlanner" || fail curobo
  st SETUP curobo_assets_ok

  # headless Vulkan + conda stand-in
  mkdir -p /workspace/vk /workspace/fakeconda/bin /workspace/fakeconda/etc/profile.d
  echo '{"file_format_version":"1.0.1","ICD":{"library_path":"libEGL_nvidia.so.0","api_version":"1.4.329"}}' > /workspace/vk/nvidia_egl.json
  cat > /workspace/fakeconda/etc/profile.d/conda.sh <<'EOF'
conda(){ if [ "$1" = activate ]; then source /workspace/$2/bin/activate; elif [ "$1" = info ]; then echo /workspace/fakeconda; elif [ "$1" = deactivate ]; then deactivate 2>/dev/null || true; fi; }
EOF
  printf '#!/bin/bash\nif [ "$1" = info ]; then echo /workspace/fakeconda; fi\n' > /workspace/fakeconda/bin/conda; chmod +x /workspace/fakeconda/bin/conda
  export VK_ICD_FILENAMES=/workspace/vk/nvidia_egl.json
  python scripts/test_render.py 2>&1 | grep -q "Render Well" || fail render
  deactivate
  st SETUP render_ok

  # DP env
  [ -d /workspace/dp ] || uv venv -q --seed -p 3.10 /workspace/dp
  ( source /workspace/dp/bin/activate && cd $DPDIR && \
    uv pip install -q torch==2.4.1 torchvision zarr==2.12.0 wandb ipdb gpustat dm_control omegaconf hydra-core==1.2.0 dill==0.3.5.1 einops==0.4.1 diffusers==0.11.1 numba==0.56.4 moviepy imageio av matplotlib termcolor sympy h5py opencv-python numpy==1.23.5 huggingface_hub==0.25.2 pandas && \
    uv pip install -q -e . && uv pip install -q -e ../../ ) || fail dp_env
  st SETUP dp_env_ok

  # wait (up to 40 min) for the Hugging Face login before downloading
  st WAITING_FOR_HF_LOGIN
  for i in $(seq 1 120); do $HFPY -c "from huggingface_hub import whoami; whoami()" >/dev/null 2>&1 && break; sleep 20; done
  $HFPY -c "from huggingface_hub import whoami; whoami()" >/dev/null 2>&1 && st HF_LOGIN_OK || fail hf_login

  # restore patched DP files (DP_K switch, agent_pos, eval runner) from the Handover Mic bundle
  $HFPY -c "from huggingface_hub import hf_hub_download as d; print(d('$HM_REPO','loopwatt_dp_save.tar',local_dir='/workspace'))" || fail hf_restore
  tar -xf /workspace/loopwatt_dp_save.tar -C $RT || fail untar
  rm -f /workspace/loopwatt_dp_save.tar
  # Beat Block Hammer checkpoint
  mkdir -p $DPDIR/checkpoints/$BBH_CK
  $HFPY -c "from huggingface_hub import hf_hub_download as d; print(d('$BBH_REPO','600.ckpt',local_dir='$DPDIR/checkpoints/$BBH_CK'))" || fail hf_bbh_ckpt
  [ -f $DPDIR/checkpoints/$BBH_CK/600.ckpt ] || fail ckpt_missing

  # trailing DDIM spacing: with DP_K and DP_TRAILING set, every K starts at t=T-1
  /workspace/rt/bin/python - <<'EOF'
p='/workspace/RoboTwin/XPolicyLab/policy/DP/diffusion_policy/policy/diffusion_unet_image_policy.py'
s=open(p).read()
if 'DP_TRAILING' not in s:
    old="        scheduler.set_timesteps(self.num_inference_steps)\n"
    assert s.count(old)==1 and 'DP_K' in s
    new=old+'''        if _k and os.environ.get("DP_TRAILING"):
            import numpy as _np
            _T = scheduler.config.num_train_timesteps; _K = int(_k)
            scheduler.timesteps = torch.from_numpy((_np.round(_np.arange(_T, 0, -_T / _K)) - 1).astype(_np.int64))
'''
    open(p,'w').write(s.replace(old,new))
print('trailing ok')
EOF
  grep -q DP_TRAILING $DPDIR/diffusion_policy/policy/diffusion_unet_image_policy.py || fail trailing_patch
  touch /workspace/.setup_done
  st SETUP_DONE
fi

export VK_ICD_FILENAMES=/workspace/vk/nvidia_egl.json PATH=/workspace/fakeconda/bin:$PATH DP_TRAILING=1
cd $RT

# ------------------------------------------------------------------ eval helper
# run_k <task> <ckpt_run_dir> <K|native> : 4 shards x 13 episodes, seeds 0-3 (same scenes as the K=1/2/4 runs)
run_k(){
  local TASK=$1 CK=$2 K=$3
  if [ "$K" = native ]; then unset DP_K; else export DP_K=$K; fi
  printf -- '--test_num\n13\n' > /workspace/args_eval
  st "EVAL_START $TASK K=$K"
  for S in 0 1 2 3; do
    ROBOTWIN_EVAL_ARGS_FILE=/workspace/args_eval timeout 4h bash $DPDIR/eval.sh demo_clean $TASK $CK aloha_agilex joint $S 0 0 dp rt > /workspace/eval_${TASK}_K${K}_s${S}.log 2>&1 &
    sleep 20
  done
  wait $(jobs -p | tail -4)
  local tot=0 n=0
  for S in 0 1 2 3; do
    local line=$(grep -a 'Final batch success rate' /workspace/eval_${TASK}_K${K}_s${S}.log | tail -1)
    local a=$(echo "$line" | sed -E 's/.*: ([0-9]+)\/([0-9]+).*/\1/'); local b=$(echo "$line" | sed -E 's/.*: ([0-9]+)\/([0-9]+).*/\2/')
    [[ "$a" =~ ^[0-9]+$ ]] && tot=$((tot+a)) && n=$((n+b))
    st "  $TASK K=$K s=$S: ${line:-NO_RESULT}"
  done
  st "RESULT $TASK K=$K: $tot/$n"
}

run_k beat_block_hammer $BBH_CK 10
run_k beat_block_hammer $BBH_CK native

finish done 30
