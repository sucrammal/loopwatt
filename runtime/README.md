# runtime
Two-process async runtime: robot process (LeRobot, 30 Hz loop) and inference process (PyTorch or TensorRT). See P1.10.

## Tools
- `patch_checkpoint.py` — writes a local copy of a trained checkpoint with `config.json` corrected
  to DDIM at a chosen K. The published DP checkpoint says `noise_scheduler_type: DDPM` with
  `num_inference_steps: null`, so a plain `from_pretrained` runs K = `num_train_timesteps` = 100
  (~4.1 s per inference on the AGX). Patching the file means `--policy.path` takes an ordinary
  directory and nothing has to monkey-patch the scheduler at load time.
- `smoke_policy.py` — pre-flight with no robot and no cameras: weights, the preprocessor/
  postprocessor pipelines from the checkpoint, CUDA or MPS, and the chunking behaviour of
  `select_action`. Run it before a trial session, and again first thing if something breaks.
- `load_policy.py` — the same DDPM→DDIM swap in-process, for loading a checkpoint that has not been
  patched on disk.
- `trt_unet.py` — swaps only `policy.diffusion.unet` for a TensorRT engine, leaving `select_action`,
  the processor pipelines and the DDIM scheduler as LeRobot wrote them. The U-Net is the only part
  that scales with K. Self-checks against PyTorch when run directly.
- `async_engine.py` — `--inference.type=asyncchunk`: chunked inference on a worker thread, so the
  control loop never blocks on the policy. Measures stall (starved ticks) against slack (buffer
  depth). Run it directly for a no-robot sync-vs-async comparison.
- `rollout_trt.py` / `rollout_async.py` — launchers that patch the above into `lerobot-rollout`
  without reimplementing its control loop. `rollout_async.py` does both and is the one to use.
