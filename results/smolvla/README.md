# SmolVLA on the Jetson AGX Orin (Nov 4, 2026)

Feasibility, power-state sweep, and a TensorRT action-expert engine for `lerobot/smolvla_base`
(450M params, 2 cameras, synthetic inputs, no arm). Raw rows: `results/smolvla_feasibility.csv`
(`dtype=native` = stock PyTorch, `dtype=trt_fp16_expert` = hybrid). Power = tegrastats AGX_MODULE
(GPU_SOC + CPU_CV + SYS_5V0), uncalibrated, same as `chunk_bench.py`.

## Stock PyTorch (MAXN, governor-managed clocks)

| | VLM prefix | K=1 | K=2 | K=4 | K=10 (default) |
|---|---|---|---|---|---|
| time per chunk (ms) | 101 | 156 | 209 | 313 | 619 |
| busy power (W) | 21.5 | 18.2 | 16.8 | 14.9 | 13.2 |

Idle 7.7 W. GPU memory 0.95 GB. Each flow step costs ~52 ms and is CPU-bound: one core at 92 %,
GPU ~43 % busy (Python launching many small kernels).

## Power-state sweep (stock PyTorch, K=10, 2 cams)

- **GPU clock (MAXN):** chunk time is flat from 1300 to 612 MHz (587 to 592 ms) because the steps are
  CPU-bound, while power drops. Energy per chunk is lowest at 612 MHz: 7.98 J vs 10.03 J at 1300 MHz (-20 %).
  Below 612 MHz the VLM prefix (GPU-bound) slows and energy rises again.
- **MODE_50W (CPU capped at 1.5 GHz):** +38 % chunk time (811 ms) and no energy saving (9.9 J). The CPU
  clock matters more than the GPU clock for stock SmolVLA.
- **Memory clock cap:** 2133 MHz costs +3 % time, 665 MHz +9 %. Much less sensitive than our Diffusion Policy.
- MODE_15W / MODE_30W not run (need a reboot).

## TensorRT action expert (hybrid, MAXN)

VLM prefix stays in PyTorch (once per chunk); the expert's denoise step is one FP16 TensorRT engine
(`export/export_smolvla_expert.py`, `runtime/trt_smolvla.py`), driven by LeRobot's own `euler_integrate`.

| | K=1 | K=2 | K=4 | K=10 |
|---|---|---|---|---|
| PyTorch chunk (ms) | 156 | 209 | 313 | 619 |
| TensorRT chunk (ms) | 103 | 109 | 121 | 160 |
| PyTorch energy / chunk (J) | 2.84 | 3.53 | 4.66 | 8.18 |
| TensorRT energy / chunk (J) | 2.36 | 2.48 | 2.84 | 3.82 |

- Per step: ~52 ms to ~6 ms. K=10 chunk 3.9x faster, energy per chunk -53 %. The VLM prefix (~100 ms)
  is now most of the chunk.
- Busy power is higher (23.8 W vs 13.2 W) because the GPU is actually used now.
- At SmolVLA's default 50 actions per chunk (1.67 s), idle power dominates: average 9.31 W vs 9.74 W.
  At 16 actions per chunk (533 ms), K=10 now fits the deadline (PyTorch did not).
- Equivalence vs PyTorch (`check_equivalence.log`): one step 0.4 % relative error vs the shipped bf16
  model (same as fp32-vs-bf16 itself); full K=10 chunk 0.3 %.
- Engine: 2 cameras only (prefix length 177 is baked in). Built at governor clocks, not pinned.

## Environment (`~/lw_vla` on the Jetson)

Separate venv so `~/lw310` is untouched: a `.pth` reuses lw310's site-packages (NVIDIA torch 2.4,
TensorRT 8.6.2), `~/lw_vla/src/lerobot` is a copy of lw310's patched LeRobot, plus `transformers 5.5.4`,
`tokenizers`, `accelerate`, `num2words` installed `--no-deps`. One local edit: transformers'
`import_utils.py` lines 148/150 compare against `2.4.0a0` so it accepts NVIDIA's `2.4.0a0` build.

## Power-state sweep with the TensorRT expert (K=10, 2 cams)

| state | PyTorch time (ms) | PyTorch energy (J) | TensorRT time (ms) | TensorRT energy (J) |
|---|---|---|---|---|
| MAXN 1300 MHz | 587 | 10.03 | 158 | 4.19 |
| MAXN 1020 MHz | 607 | 9.20 | 173 | 3.79 |
| MAXN 816 MHz | 582 | 8.48 | 184 | **3.65** |
| MAXN 612 MHz | 592 | **7.98** | 225 | 3.78 |
| MAXN 408 MHz | 651 | 8.20 | 298 | 4.25 |
| MAXN 306 MHz | 679 | 8.38 | 369 | 4.89 |
| MODE_50W 816 MHz | 811 | 9.89 | 221 | 3.82 |
| MAXN 1300, EMC cap 2133 | 603 | 9.77 | 173 | 4.23 |
| MAXN 1300, EMC cap 665 | 641 | 10.12 | 289 | 5.63 |

- With TensorRT the chunk is GPU-bound: time now scales with the GPU clock (158 ms at 1300 MHz, 369 ms at 306).
- **The energy-optimal GPU clock moves with the software:** 612 MHz for stock PyTorch, 816 MHz with
  TensorRT (`smolvla_gpu_clock.png`). Same model, same board, different best setting.
- Best vs best: 3.65 J (TensorRT @ 816) vs 7.98 J (PyTorch @ 612), -54 %. Vs running stock at full clock
  (10.03 J), -64 %.
- MODE_50W no longer hurts much (the CPU is not the bottleneck any more), and the memory clock now matters:
  capping it at 665 MHz costs +84 % time and +34 % energy.

## Next

- TensorRT for the VLM prefix (vision encoder + 16 text layers) would cut the remaining ~100 ms.
- Fine-tune on `loopwatt_slot_v2_full` and run arm trials.
