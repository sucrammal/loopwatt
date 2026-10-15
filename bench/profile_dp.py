"""Break one Diffusion Policy inference into its parts: what it costs and where the time goes.

Builds the same random-weight policy as chunk_bench.py (same CLI shape args), then reports:
  - parameters and FLOPs of the image encoder (runs once per inference) and the U-Net (runs K times)
  - GPU time of each part (CUDA events), for a sanity check against the GPU's peak throughput
  - U-Net step time at batch 1, 4, 16 in fp32 and fp16 autocast. If time barely grows with batch,
    the step is not compute-bound (it is bound by weight-memory traffic, kernel efficiency or launch
    overhead), so FLOP counts don't predict latency and memory clock / engine matter more than GPU clock.
  - CPU time to enqueue one U-Net step (no sync): the Python + kernel-launch cost per step.
(torch.profiler kernel timing needs root on Jetson (CUPTI), so it isn't used.)

Example (Jetson): python bench/profile_dp.py --k 16 --horizon 64
"""

import argparse
import statistics
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

from chunk_bench import build_policy, make_batch
from lerobot.utils.constants import OBS_IMAGES


def gpu_ms(fn, reps: int) -> float:
    """Median time of fn() measured with CUDA events (includes CPU dispatch if the GPU waits on it)."""
    times = []
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def flops(fn) -> int:
    with FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops()


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--cams", type=int, default=2)
    p.add_argument("--cam-hw", type=int, nargs=2, default=[480, 640])
    p.add_argument("--resize", type=int, nargs=2, default=[240, 320])
    p.add_argument("--crop-ratio", type=float, default=0.9)
    p.add_argument("--reps", type=int, default=20)
    args = p.parse_args()
    args.device = "cuda"
    if args.resize == [0, 0]:
        args.resize = None

    policy = build_policy(args, args.k)
    model = policy.diffusion
    batch = make_batch(args)
    b = dict(batch)
    b[OBS_IMAGES] = torch.stack([b[key] for key in policy.config.image_features], dim=-4)

    cond = model._prepare_global_conditioning(b)
    sample = torch.randn(1, args.horizon, 6, device="cuda")
    t = torch.full((1,), 10, dtype=torch.long, device="cuda")

    def enc():
        return model._prepare_global_conditioning(b)

    def unet():
        return model.unet(sample, t, global_cond=cond)

    def full():
        return policy.predict_action_chunk(batch)

    for _ in range(5):
        full()
    torch.cuda.synchronize()

    n_enc = sum(x.numel() for x in model.rgb_encoder.parameters())
    n_unet = sum(x.numel() for x in model.unet.parameters())
    f_enc, f_unet = flops(enc), flops(unet)
    t_enc, t_unet, t_full = gpu_ms(enc, args.reps), gpu_ms(unet, args.reps), gpu_ms(full, args.reps)

    print(f"config: horizon {args.horizon}, K {args.k}, {args.cams} cams {args.cam_hw} -> resize {args.resize}, "
          f"crop {args.crop_ratio}")
    print(f"image encoder: {n_enc / 1e6:6.1f} M params  {f_enc / 1e9:7.2f} GFLOP  {t_enc:7.1f} ms  "
          f"({f_enc / t_enc / 1e9:6.1f} TFLOP/s achieved)")
    print(f"U-Net (1 step): {n_unet / 1e6:5.1f} M params  {f_unet / 1e9:7.2f} GFLOP  {t_unet:7.1f} ms  "
          f"({f_unet / t_unet / 1e9:6.1f} TFLOP/s achieved)")
    print(f"predicted full inference: enc + K x U-Net = {t_enc + args.k * t_unet:.1f} ms   measured: {t_full:.1f} ms")
    print(f"total work per inference: {(f_enc + args.k * f_unet) / 1e9:.1f} GFLOP")

    for bs in (1, 4, 16):
        x = torch.randn(bs, args.horizon, 6, device="cuda")
        tb = torch.full((bs,), 10, dtype=torch.long, device="cuda")
        cb = cond.expand(bs, -1).contiguous()
        f32 = gpu_ms(lambda: model.unet(x, tb, global_cond=cb), args.reps)
        with torch.autocast("cuda", dtype=torch.float16):
            f16 = gpu_ms(lambda: model.unet(x, tb, global_cond=cb), args.reps)
        print(f"U-Net step, batch {bs:2d}: fp32 {f32:6.1f} ms   fp16 autocast {f16:6.1f} ms")

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    unet()
    enqueue = (time.perf_counter() - t0) * 1e3
    torch.cuda.synchronize()
    print(f"CPU time to enqueue one U-Net step (no sync): {enqueue:.1f} ms")


if __name__ == "__main__":
    main()
