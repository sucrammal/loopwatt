#!/bin/bash
# SmolVLA power-state sweep on the AGX Orin. One sudo password, no reboots. Run inside tmux:
#   tmux new -s vlasweep ~/lw_vla_sweep.sh                      # stock PyTorch SmolVLA
#   tmux new -s vlasweep "~/lw_vla_sweep.sh trt"                # action expert in TensorRT (runtime/trt_smolvla.py)
# States: MAXN at 6 GPU clocks, MODE_50W at 3 GPU clocks, MAXN@1300 with the memory clock capped.
# MODE_15W / MODE_30W need a reboot (TPC gating) and are left out.
cd ~/loopwatt && source ~/lw_vla/bin/activate
LOG=results/lw_vla_sweep_$(date +%m%d_%H%M).log
exec > >(tee -a "$LOG") 2>&1
echo "Enter the sudo password once."
sudo -v || exit 1
while true; do sudo -n true; sleep 50; done & KA=$!
CAP=/sys/kernel/nvpmodel_clk_cap/emc
ORIG=$(cat $CAP)
cleanup() { echo $ORIG | sudo -n tee $CAP >/dev/null; sudo -n bash bench/set_power_state.sh restore; kill $KA 2>/dev/null; }
trap cleanup EXIT
OUT=results/smolvla_feasibility.csv
ENG=""; [ "${1:-}" = trt ] && ENG="--engine-dir export/engines/smolvla_expert_2cam"
run() {  # $1 tag
  flock /tmp/lw_gpu.lock python analysis/smolvla_feasibility.py --tag "$1" --steps 1,2,4,10 --cams 2 \
    --iters 15 --warmup 3 --out $OUT $ENG
}
for G in 1300 1020 816 612 408 306; do
  TAG=$(sudo -n bash bench/set_power_state.sh 0 $G) && sleep 3 && run "$TAG"
done
for G in 816 612 408; do
  TAG=$(sudo -n bash bench/set_power_state.sh 3 $G) && sleep 3 && run "$TAG"
done
for EMC in 2133 665; do
  TAG=$(sudo -n bash bench/set_power_state.sh 0 1300)
  HZ=$EMC; [ $EMC = 665 ] && HZ=665.6
  echo $(python3 -c "print(int($HZ*1e6))") | sudo -n tee $CAP >/dev/null; sleep 3
  run "${TAG}_emccap${EMC}"
  echo $ORIG | sudo -n tee $CAP >/dev/null
done
echo "SMOLVLA SWEEP DONE. Board restored to MAXN, EMC cap $ORIG. Results in $OUT"
