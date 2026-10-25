# runtime

Running a trained policy on the arm. The proposal described two processes; what works is one
process with the policy on a **worker thread** (`async_engine.py`), which removes the control-loop
freeze without the IPC.

Everything here hooks into `lerobot-rollout` rather than reimplementing its control loop, so the
observation and action queues, the processor pipelines, the DDIM scheduler, the `n_action_steps`
slice and the cadence telemetry all stay LeRobot's own code.

| File | What it does |
|---|---|
| `rollout_async.py` | **The launcher to use.** `lerobot-rollout` plus `--inference.type=asyncchunk` and, optionally, `--trt-engine-dir` for the TensorRT U-Net. The two compose |
| `async_engine.py` | The async engine: chunked inference off the control thread. A landing chunk **replaces** the buffer and drops its first `d = ceil(L/dt)` actions. Run directly for a no-robot sync-vs-async comparison, or with `--selftest` to assert the spliced commands are bit-identical to the sync engine's |
| `trt_unet.py` | Swaps only `policy.diffusion.unet` for a TensorRT engine. The U-Net is the only part that scales with K, so this captures nearly all of the speedup while leaving `select_action` untouched. Self-checks against PyTorch when run directly |
| `trt_dp.py` | Full TensorRT inference path, and the shared engine wrapper (`TRTEngine`, `shape_key`, `resize_and_crop`) that `trt_unet.py`, `bench/` and `export/` all import. It has no `select_action`, so it cannot be driven by `lerobot-rollout` — use it for benchmarks, not trials |
| `patch_checkpoint.py` | Writes a local copy of a checkpoint with `config.json` corrected to DDIM at a chosen K. Needed because the published DP checkpoints say `noise_scheduler_type: DDPM` with `num_inference_steps: null`, so a plain `from_pretrained` runs all 100 training timesteps — about 4.1 s per inference on the AGX |
| `load_policy.py` | The same DDPM→DDIM swap in-process, for a checkpoint that has not been patched on disk |
| `smoke_policy.py` | Pre-flight with no robot and no cameras: weights, the checkpoint's own pre/post processors, CUDA, and the chunking behaviour of `select_action`. Run it before a trial session, and first thing when something breaks |

Why our own async engine: LeRobot's `RTCInferenceEngine` is gated behind `policy.supports_rtc()`,
which only the flow-matching VLAs implement — Diffusion and ACT both inherit `return False`. RTC is
also the wrong fit here, because its guided mode corrects the prefix by autograd through the
denoiser, which costs a backward pass per denoising step and cannot run on a TensorRT engine. Plain
overlap needs no gradients, so it composes with `trt_unet.py`.

Overlap removes the stall, not the staleness: an action is still computed from an observation `L`
old. Getting that backwards is what broke the first version of the engine — see
[`../docs/P1_results.md`](../docs/P1_results.md).
