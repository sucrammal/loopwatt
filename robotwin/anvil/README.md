# RoboTwin K sweep on Anvil

Question (Wan, Dec 3): is the denoising-step knob K degenerate only because SmolVLA is a
flow-matching policy on LIBERO? Train RoboTwin's Diffusion Policy baseline on a stacking task
and score it at K = 100 (DDPM, as trained), 16, 8, 4, 2, 1 (DDIM), 100 trials each.
If success moves with K, K is a real knob and the energy/latency coupling has something to act on.

Where: Purdue Anvil (ACCESS allocation CIS261811, GPU). RoboTwin needs Linux + NVIDIA + Vulkan.

| step | script | where | time |
|---|---|---|---|
| 0 | add your SSH key via ondemand.anvil.rcac.purdue.edu (Clusters > Anvil Shell Access) | browser | 2 min |
| 1 | `bash anvil/anvil_setup.sh` | login node | ~40 min (conda, pip, assets, data) |
| 2 | `sbatch anvil/vulkan_check.slurm` | GPU node | 5 min. **Gate**: SAPIEN renders a frame. If not, stop; RoboTwin cannot run here. |
| 3 | `sbatch anvil/dp_train.slurm stack_blocks_two` | GPU node | a few hours |
| 4 | `sbatch anvil/dp_ksweep.slurm stack_blocks_two` | GPU node | ~1 h per K |

`anvil/lw_k_override.py` is applied by `anvil/anvil_setup.sh`: it lets `LW_K=<n>` swap the trained DDPM
scheduler for DDIM with n steps at load time, without retraining. Unset = original 100-step DDPM.
