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
