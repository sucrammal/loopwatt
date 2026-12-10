# RoboTwin K sweep (Diffusion Policy)

How many denoising steps (K) does Diffusion Policy need in RoboTwin? This folder has the
patches, scripts and raw results for the sweep on two tasks.

## Results

DP (head camera + joint state), trained 600 epochs on RoboTwin's 50 `demo_clean` episodes per
task, `aloha_agilex` embodiment. Each cell is 52 evaluation episodes (4 shards x 13, seeds 0-3,
same scenes for every K). Standard error at this sample size is roughly +/-5 to 7 points.

| K (denoising steps) | Handover Mic | Beat Block Hammer |
|---|---|---|
| 1 | 0/52 (0%) | 1/52 (2%) |
| 2 | 0/52 (0%) | 0/52 (0%) |
| 3 | 22/52 (42%) * | not run |
| 4 | 16/52 (31%), 21/52 (40%) * | 6/52 (12%) |
| 10 | 20/52 (38%) * | 10/52 (19%) |
| 100 (native DDPM) | 20/52 (38%) | 9/52 (17%) |

\* From the first Handover Mic sweep (Dec 5), which used diffusers' default "leading" DDIM
spacing. K >= 3 from that sweep is usable. Its K=1 and K=2 runs were not (see below) and were
rerun with trailing spacing; the K=1 and K=2 rows above are the reruns. K=4 was run both ways.

**Takeaway:** on both tasks success is ~0 below K=3 and flat within noise above it. K is a
floor, not an accuracy/latency tradeoff, for this policy. Running K=3 or 4 instead of 100 costs
nothing in success.

Raw status logs are in `runpod/results/`. Per-episode eval logs are on Hugging Face
(`loopwatt/robotwin-dp-handover-mic`: `queue_logs.tgz`; `loopwatt/robotwin-dp-beat-block-hammer`:
`bbh_k10_native_logs.tgz`).

## How K is changed

The policy is trained with DDPM at 100 steps. At eval time, setting `DP_K=<steps>` swaps in a
DDIM sampler on the same weights (`runpod/patches/xpolicylab_dp.diff`). With `DP_K` unset the native
100-step DDPM sampler runs.

`DP_TRAILING=1` fixes the step spacing. The old diffusers version DP pins (0.11.1) spaces DDIM
steps "leading", so K=1 runs a single step at t=0 and K=2 starts at t=50, i.e. the sampler never
starts from the noise level the model expects. Trailing spacing starts every K at t=99
(K=1 -> [99], K=2 -> [99, 49]). K=1 and K=2 still fail with the fix, so the floor is real.

## Versions

- RoboTwin: `11702113eb0ef07d57222e2de88770d020b925c5`
- XPolicyLab submodule: `e17e8b0934d193374a1aa16d90c9f0c64ca46d2e`
- Patches apply inside the submodule, from the RoboTwin root: `git -C XPolicyLab apply /path/to/robotwin/runpod/patches/xpolicylab_dp.diff`
  (K switch + trailing spacing, `agent_pos` enabled in the task config, checkpoint every 150
  epochs, wandb offline)

## Checkpoints (Hugging Face, private, `loopwatt` org)

- `loopwatt/robotwin-dp-handover-mic`: `loopwatt_dp_save.tar` (600-epoch checkpoint + patched DP files)
- `loopwatt/robotwin-dp-beat-block-hammer`: `600.ckpt`

## Reproducing

Ran on RunPod (A40 and RTX A5000), "PyTorch 2.8.0 / CUDA 13.2 / Ubuntu 24.04" template, 120 GB disk.

`runpod/scripts/bbh_k10_native.sh` is the complete, working end-to-end script: environment setup,
restore of the patched DP files and the Beat Block Hammer checkpoint from Hugging Face, the
K=10 and native evals, upload, and pod self-termination. It needs `huggingface-cli login` done
once on the pod (it waits for that). Setup takes about 10 minutes; each 52-episode eval takes
about an hour on an A40.

The Dec 8 run (Handover Mic K=1/2/4 rerun, Beat Block Hammer training, Beat Block Hammer
K=1/2/4) used the same setup and `run_k` function, plus:

```
bash scripts/download_xpolicylab_data.sh beat_block_hammer
cd XPolicyLab/policy/DP && bash train.sh demo_clean beat_block_hammer aloha_agilex joint 0 0
```

Other scripts are the individual pieces from the first pod:

- `setup.sh`, `curobo.sh`, `dp_setup.sh`: simulator env, curobo build against CUDA 12.6, DP env
- `patch_k.py`: adds the `DP_K` switch (already included in the diff)
- `kgate.sh`: the first Handover Mic sweep runner (leading spacing)

Things that were needed to make RoboTwin run headless on RunPod, all handled in the script:

- Vulkan ICD pointed at `libEGL_nvidia.so.0` for rendering
- a small `conda` stand-in so RoboTwin's `eval.sh` can activate the uv venvs
- curobo built with CUDA 12.6 toolchain (the image ships CUDA 13; `TORCH_CUDA_ARCH_LIST=8.6`,
  so Ampere GPUs only)
- sapien `urdf_loader.py` and mplib `planner.py` one-line fixes from RoboTwin's install notes
- download assets before importing the curobo planner

## Not done yet

- Per-phase K (low K for the reach, K>=3 at the handoff)
- K=3 on Beat Block Hammer
- The cross cell with LIBERO: DP on LIBERO, or SmolVLA on RoboTwin
- Latency and power per K on the Jetson boards (needed for energy per success)
