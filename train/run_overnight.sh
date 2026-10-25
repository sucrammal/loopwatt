#!/usr/bin/env bash
# Retrain DP and ACT on the scene-v2 dataset, unattended. See docs/training_plan_v2.md.
#
#   bash train/run_overnight.sh                 # DP then ACT (or in parallel on 2+ GPUs)
#   DP_STEPS=100000 bash train/run_overnight.sh  # shorter DP run
#   ONLY=dp bash train/run_overnight.sh          # just one of them
#
# DP runs first: it is the policy on the critical path (best v1 result was DP at 3/10, ACT 0/10),
# so if only one run finishes it should be that one.
set -uo pipefail

DATASET=${DATASET:-loopwatt/loopwatt_slot_v2_full}
DP_REPO=${DP_REPO:-loopwatt/slot_v2_diffusion_h64}
ACT_REPO=${ACT_REPO:-loopwatt/slot_v2_act_c100}
DP_STEPS=${DP_STEPS:-200000}
ACT_STEPS=${ACT_STEPS:-100000}
BATCH=${BATCH:-64}
WORKERS=${WORKERS:-16}
SAVE_FREQ=${SAVE_FREQ:-10000}
ONLY=${ONLY:-both}
OUT=${OUT:-outputs/train}
HERE=$(cd "$(dirname "$0")" && pwd)

# Fail before burning an hour, not after. A private dataset plus a missing login is the single
# most likely way for this to be dead on arrival.
command -v lerobot-train >/dev/null || { echo "lerobot-train not on PATH; pip install 'lerobot[all]==0.6.2'" >&2; exit 1; }
python -c "
from huggingface_hub import HfApi
me = HfApi().whoami()
orgs = [o['name'] for o in me.get('orgs', [])]
assert 'loopwatt' in orgs or me['name'] == 'loopwatt', f\"no loopwatt access as {me['name']} (orgs: {orgs}); run: hf auth login\"
print(f\"hub ok: {me['name']}, orgs={orgs}\")
" || exit 1

N_GPU=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo 0)
[ "$N_GPU" -ge 1 ] || { echo "no CUDA device visible" >&2; exit 1; }
echo "GPUs visible: $N_GPU"

mkdir -p "$OUT"

# Fix 1 is do_mask_loss_for_padding; fix 2 is drop_n_last_frames=47 (the shipped default is 7, the
# pusht value). Fix 3 is --ema.enable: off by default in LeRobot, standard for diffusion policies,
# and the `-ema` sibling repo is the one to evaluate. horizon=64 is not a fix, it is headroom for
# the T_a sweep: T_a + d <= horizon - (n_obs_steps - 1). crop_shape is pinned by the TensorRT
# engine and the power grid -- if you OOM, lower BATCH, not the crop.
run_dp() {
  local job=slot_v2_diffusion_h64
  lerobot-train \
    --dataset.repo_id="$DATASET" \
    --policy.type=diffusion \
    --policy.horizon=64 \
    --policy.n_action_steps=16 \
    --policy.n_obs_steps=2 \
    --policy.drop_n_last_frames=47 \
    --policy.do_mask_loss_for_padding=true \
    --policy.noise_scheduler_type=DDIM \
    --policy.num_inference_steps=16 \
    --policy.crop_shape="[432,576]" \
    --policy.use_amp=true --policy.device=cuda \
    --ema.enable=true \
    --policy.push_to_hub=true --policy.repo_id="$DP_REPO" \
    --output_dir="$OUT/$job" --job_name="$job" \
    --batch_size="$BATCH" --num_workers="$WORKERS" \
    --steps="$DP_STEPS" --save_freq="$SAVE_FREQ" --log_freq=100 \
    --wandb.enable=true --wandb.project=loopwatt --wandb.mode=online
}

# No EMA and no padding flags for ACT, deliberately: it has no drop_n_last_frames field,
# modeling_act.py:149 masks padded actions out of the L1 loss unconditionally, and EMA is a
# diffusion-policy practice its reference implementation does not use. chunk_size=100 is ACT's
# native value; ours was trained at 32, which is what broke it.
run_act() {
  local job=slot_v2_act_c100
  lerobot-train \
    --dataset.repo_id="$DATASET" \
    --policy.type=act \
    --policy.chunk_size=100 \
    --policy.n_action_steps=16 \
    --policy.use_amp=true --policy.device=cuda \
    --policy.push_to_hub=true --policy.repo_id="$ACT_REPO" \
    --output_dir="$OUT/$job" --job_name="$job" \
    --batch_size="$BATCH" --num_workers="$WORKERS" \
    --steps="$ACT_STEPS" --save_freq="$SAVE_FREQ" --log_freq=100 \
    --wandb.enable=true --wandb.project=loopwatt --wandb.mode=online
}

# One training plus its checkpoint uploader, as a unit. The uploader is the only thing standing
# between a reclaimed pod and a lost night, since lerobot-train pushes nothing until the loop
# finishes (lerobot_train.py:1120).
supervise() {
  local name=$1 fn=$2 repo=$3 gpu=${4:-}
  local job_out="$OUT/$name"
  local stop="$job_out/.uploader-stop"
  mkdir -p "$job_out"
  rm -f "$stop"

  python "$HERE/upload_checkpoints.py" \
    --output-dir "$job_out" --repo-id "$repo" --stop-file "$stop" \
    > "$job_out/uploader.log" 2>&1 &
  local up_pid=$!

  echo "=== $name starting $(date -Is)${gpu:+ on GPU $gpu}"
  local start=$SECONDS
  if [ -n "$gpu" ]; then CUDA_VISIBLE_DEVICES="$gpu" $fn > "$job_out/train.log" 2>&1
  else $fn > "$job_out/train.log" 2>&1; fi
  local rc=$?
  echo "=== $name exited rc=$rc after $(( (SECONDS - start) / 60 )) min"

  # Let the uploader take the final checkpoint before it goes away. On a clean finish
  # lerobot-train has already pushed the loadable model to the repo root; this is the backup.
  touch "$stop"
  wait "$up_pid" 2>/dev/null
  return $rc
}

# Projected finish, printed once the loop is actually moving. This is the number that decides
# whether DP_STEPS=200000 is realistic on this GPU -- see docs/training_plan_v2.md.
project() {
  local log=$1 total=$2 name=$3
  ( for _ in $(seq 1 60); do
      sleep 30
      # LeRobot logs "step:200 ... 1.234s" style lines every --log_freq steps.
      local line
      line=$(grep -oE "step:[0-9]+" "$log" 2>/dev/null | tail -1)
      [ -n "$line" ] || continue
      local step=${line#step:}
      [ "$step" -ge 200 ] 2>/dev/null || continue
      local elapsed=$(( $(date +%s) - $(stat -c %Y "$log" 2>/dev/null || echo 0) ))
      python - "$log" "$step" "$total" "$name" <<'PY'
import os, sys, time
log, step, total, name = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
elapsed = time.time() - os.path.getctime(log)
per = elapsed / max(step, 1)
eta_h = per * (total - step) / 3600
print(f"\n=== {name}: {per:.3f} s/step at step {step} -> ~{eta_h:.1f} h remaining "
      f"({total} steps total). Finishes about {time.strftime('%a %H:%M', time.localtime(time.time() + eta_h*3600))}.")
print("=== If that is past when you wake up, relaunch with DP_STEPS=100000: the loadable")
print("=== push only happens after the loop finishes.\n")
PY
      return
    done ) &
}

rc=0
if [ "$N_GPU" -ge 2 ] && [ "$ONLY" = both ]; then
  echo "two GPUs: running DP and ACT in parallel"
  supervise slot_v2_diffusion_h64 run_dp "$DP_REPO" 0 & dp_pid=$!
  supervise slot_v2_act_c100 run_act "$ACT_REPO" 1 & act_pid=$!
  project "$OUT/slot_v2_diffusion_h64/train.log" "$DP_STEPS" "DP"
  wait $dp_pid || rc=1
  wait $act_pid || rc=1
else
  # One GPU: sequential. Concurrent runs on a single GPU roughly halve each other's throughput
  # and invite OOM, so there is nothing to gain.
  if [ "$ONLY" != act ]; then
    project "$OUT/slot_v2_diffusion_h64/train.log" "$DP_STEPS" "DP"
    supervise slot_v2_diffusion_h64 run_dp "$DP_REPO" || rc=1
  fi
  if [ "$ONLY" != dp ]; then
    supervise slot_v2_act_c100 run_act "$ACT_REPO" || rc=1
  fi
fi

echo
echo "=== done $(date -Is), rc=$rc"
echo "evaluate:  $DP_REPO-ema   (DP: EMA weights, not the live ones)"
echo "           $ACT_REPO"
echo "backups:   https://huggingface.co/$DP_REPO/tree/main/checkpoints"
echo "logs:      $OUT/*/train.log  and  $OUT/*/uploader.log"
exit $rc
