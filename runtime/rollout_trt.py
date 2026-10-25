"""lerobot-rollout, with the Diffusion Policy U-Net running on TensorRT.

Takes every flag `python -m lerobot.scripts.lerobot_rollout` takes, plus:

    --trt-engine-dir <dir>     engines from export/export_onnx.py --policy-path + build_engines.sh
    --trt-precision fp16|fp32  which built engine to load (default fp16)

Those two are stripped from argv before draccus parses the rest, so nothing else changes.

What this buys. PyTorch L = 21 + 41*K ms, so at horizon 32 K=16 is infeasible at every T_a: the
deadline needs T_a >= 21 while the horizon constraint T_a + d <= 31 needs T_a <= 10. Moving the
U-Net to TensorRT drops the per-step cost by roughly 5x, which brings K=16 (and K=32) back into
range and cuts d from 21 to about 5 -- and the offline sweep found action error roughly flat in K
but strongly worse with delay, so the smaller d is the part that should matter.

Only the U-Net moves. The encoder stays in PyTorch because it runs once per inference, not K times.
Everything else is LeRobot's own code path: select_action's observation and action queues, the
processor pipelines, the DDIM scheduler, the n_action_steps slice, the rollout strategy and its
cadence telemetry. The hook is lerobot.rollout.context._load_pretrained_policy, which
build_rollout_context resolves as a module global at call time.

Check the engine against PyTorch before trusting a trial:
  python runtime/trt_unet.py <ckpt dir> <engine dir> --precision fp16

Example:
  python runtime/rollout_trt.py \
    --trt-engine-dir export/engines/dp_peg_h32 \
    --strategy.type=base --inference.type=sync \
    --policy.path=$HOME/ckpt/loopwatt_peg_diffusion_k16 \
    --robot.type=so100_follower --robot.port=/dev/ttyACM0 --robot.id=my_follower ...
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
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
    if not engine_dir:
        sys.exit("--trt-engine-dir is required; without it use lerobot.scripts.lerobot_rollout directly")
    engine_dir = Path(engine_dir).expanduser()

    import lerobot.rollout.context as context

    from runtime.trt_unet import attach_trt_unet

    load_pretrained_policy = context._load_pretrained_policy

    def load_with_trt_unet(policy_config):
        policy = load_pretrained_policy(policy_config)
        if policy_config.type != "diffusion":
            sys.exit(f"--trt-engine-dir applies to a diffusion policy, not '{policy_config.type}'")
        attach_trt_unet(policy, engine_dir, precision)
        print(f"[trt] U-Net -> {engine_dir}/unet_{precision}.plan  "
              f"(K={policy.diffusion.num_inference_steps}, encoder stays in PyTorch)")
        return policy

    context._load_pretrained_policy = load_with_trt_unet

    from lerobot.scripts.lerobot_rollout import main as rollout_main

    rollout_main()


if __name__ == "__main__":
    main()
