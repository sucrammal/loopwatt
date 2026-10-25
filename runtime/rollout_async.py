"""lerobot-rollout with asynchronous chunked inference, and optionally the TensorRT U-Net.

Takes every flag `python -m lerobot.scripts.lerobot_rollout` takes. Select the engine the normal
way, with `--inference.type=asyncchunk`; its options are draccus fields, so `--inference.prefetch`
and `--inference.metrics_path` work like any other. The only extra flags this wrapper strips are:

    --trt-engine-dir <dir>     swap the DP U-Net for a TensorRT engine (see runtime/trt_unet.py)
    --trt-precision fp16|fp32  which built engine to load (default fp16)

The two compose, which is the point: plain overlap needs no gradients, unlike RTC's guided mode,
so the async engine and the TensorRT U-Net can run together. That combination -- L cut ~9x per
denoising step *and* the remaining latency hidden under execution -- is the configuration the P1
controller is supposed to be choosing among.

Example (async + TensorRT, K=16):

  python runtime/rollout_async.py \
    --trt-engine-dir export/engines/dp_peg_h32 \
    --inference.type=asyncchunk --inference.metrics_path=results/async_trace.csv \
    --strategy.type=base \
    --policy.path=$HOME/ckpt/loopwatt_peg_diffusion_k16 \
    --robot.type=so100_follower --robot.port=/dev/ttyACM0 --robot.id=my_follower ...

Sanity-check the engine offline first; it needs no robot:

  python runtime/async_engine.py ~/ckpt/loopwatt_peg_diffusion_k16 --fps 30 --ticks 300
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _take_flag(name: str, default: str | None = None) -> str | None:
    """Remove `--name value` or `--name=value` from sys.argv and return the value."""
    argv, value, i = sys.argv, default, 1
    while i < len(argv):
        if argv[i] == name and i + 1 < len(argv):
            value = argv[i + 1]
            del argv[i : i + 2]
            continue
        if argv[i].startswith(name + "="):
            value = argv[i].split("=", 1)[1]
            del argv[i]
            continue
        i += 1
    return value


def main():
    engine_dir = _take_flag("--trt-engine-dir")
    precision = _take_flag("--trt-precision", "fp16")

    # Importing the module registers "asyncchunk" with draccus; install() teaches the rollout
    # factory how to build it. Both must happen before draccus parses --inference.type.
    from runtime.async_engine import install

    install()

    if engine_dir:
        engine_dir = Path(engine_dir).expanduser()
        import lerobot.rollout.context as context

        from runtime.trt_unet import attach_trt_unet

        load_pretrained_policy = context._load_pretrained_policy

        def load_with_trt_unet(policy_config):
            policy = load_pretrained_policy(policy_config)
            if policy_config.type != "diffusion":
                sys.exit(f"--trt-engine-dir applies to a diffusion policy, not '{policy_config.type}'")
            attach_trt_unet(policy, engine_dir, precision)
            print(
                f"[trt] U-Net -> {engine_dir}/unet_{precision}.plan  "
                f"(K={policy.diffusion.num_inference_steps}, encoder stays in PyTorch)"
            )
            return policy

        context._load_pretrained_policy = load_with_trt_unet

    from lerobot.scripts.lerobot_rollout import main as rollout_main

    rollout_main()


if __name__ == "__main__":
    main()
