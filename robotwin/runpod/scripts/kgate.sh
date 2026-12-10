#!/bin/bash
# usage: bash kgate.sh <episodes_per_shard> <K list...>   (K=100 = default 100-step DDPM)
cd /workspace/RoboTwin
export VK_ICD_FILENAMES=/workspace/vk/nvidia_egl.json PATH=/workspace/fakeconda/bin:$PATH HF_HUB_ENABLE_HF_TRANSFER=0
N=$1; shift
printf -- '--test_num\n%s\n' "$N" > /workspace/args_kgate
for K in "$@"; do
  if [ "$K" = 100 ]; then unset DP_K; else export DP_K=$K; fi
  echo "=== K=$K start $(date -u +%H:%M:%S)" >> /workspace/kgate_results.txt
  for S in 0 1 2 3; do
    ROBOTWIN_EVAL_ARGS_FILE=/workspace/args_kgate bash XPolicyLab/policy/DP/eval.sh demo_clean handover_mic demo_clean-handover_mic-aloha_agilex-joint-0 aloha_agilex joint $S 0 0 dp rt > /workspace/kgate_K${K}_s${S}.log 2>&1 &
    sleep 20
  done
  wait
  for S in 0 1 2 3; do echo "K=$K s=$S: $(grep -a 'Final batch success rate' /workspace/kgate_K${K}_s${S}.log | tail -1)" >> /workspace/kgate_results.txt; done
  echo "K=$K end $(date -u +%H:%M:%S)" >> /workspace/kgate_results.txt
done
echo KGATE_DONE >> /workspace/kgate_results.txt
