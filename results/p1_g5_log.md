# G5 success-rate log (peg insertion, 10-trial blocks)

Gate G5 wants >= 12/20 (60%) from one policy at a fixed configuration. These are the blocks run so
far, all on the AGX at MAXN / GPU 1300 MHz, `--strategy.type=base --inference.type=sync`, cameras
locked by `robot/camsettings.sh` (front mean luma ~102, wrist ~114).

`d` = ceil(L / 33.3 ms), the number of control ticks the arm holds its last commanded action while
an inference runs. The DP horizon is 32 and n_obs_steps is 2, so the staleness constraint is
T_a + d <= 31.

| block | policy | engine | K | T_a | L_med | d | frozen | result | rate |
|---|---|---|---|---|---|---|---|---|---|
| 1 | DP | PyTorch | 8 | 16 | 346 ms | 11 | 38% | 0/10 | 0% |
| 2 | DP | PyTorch | 4 | 16 | 183 ms | 6 | 21% | 1/10 | 10% |
| 3 | DP | TRT U-Net hybrid | 16 | 16 | ~92 ms | 3 | 10% | 3/10 | 30% |
| 4 | ACT | PyTorch | n/a | 16 | pending | | | | |

At n=10 the 95% interval is about +/-2*sqrt(p(1-p)/n), i.e. +/-29 points at p=0.3. Blocks 2 and 3
therefore **overlap**: 1/10 vs 3/10 is not a significant difference on its own. The direction matches
the mechanism (d drops 6 -> 3 while K doubles) and matches Mikul's offline sweep (action error flat
in K, +23% at d=8), so it is worth extending block 3 to 20 trials before drawing a conclusion -- but
as it stands it is suggestive, not evidence.

Every block shares the same failure mode: pick and approach succeed, mating fails. That is the
phase the `drop_n_last_frames=7` bug corrupts (it should be `horizon + n_obs_steps - 2 = 47` for
horizon 64, or 15 for the current horizon 32), so the retrain is still the main lever on G5 and no
runtime knob is expected to close a 30% -> 60% gap by itself.

## Asynchronous execution is unavailable for both policies

`lerobot-rollout --inference.type=rtc` requires `policy.supports_rtc()`, which only pi0, pi05,
smolvla, groot, evo1 and molmoact2 implement (`policies/pretrained.py:278` returns False by
default). ACT and Diffusion both inherit the default, so LeRobot raises
`RTC inference is not supported by policy type '<type>'` for either one. The earlier n_obs_steps
reading was not the operative constraint.

So every number above is synchronous, and asynchronous execution has to come from us, not from
LeRobot's RTC engine. That is a P1 finding in its own right: the proposal's async execution model is
not something the stock stack provides for small policies.

### Resolved: runtime/async_engine.py

`--inference.type=asyncchunk` overlaps inference with execution by running the policy on a worker
thread and letting the control loop pop from a buffer. It is deliberately not RTC: RTC's guided mode
computes its prefix correction by autograd through the denoiser (`modeling_rtc.py:159`), which costs
a backward pass per denoising step and cannot run on a TensorRT engine. Plain overlap needs no
gradients, so it composes with `runtime/trt_unet.py`.

Verified offline on the Mac (MPS, `~/ckpt/dp_k8`, horizon 32, K=8, 240 ticks at a nominal 30 Hz),
with the test loop reproducing LeRobot's own pacing -- deadline measured from each tick's own start,
so an overrunning tick is never clawed back (`cycle_timer.py:379`):

| engine | elapsed | effective Hz | late ticks | steady-state stalls |
|---|---|---|---|---|
| sync | 12.49 s | **19.22** | 18 | 0 |
| asyncchunk | 8.00 s | **29.98** | 0 | 0 |

L_med was 313 ms (d=10). The async run held the nominal rate exactly, with a slack floor of 5 ticks
-- the buffer fell to 5 of 16 at the worst moment and never emptied. The 10 stalls it does report
are the one-off cost of filling the first chunk, which LeRobot excludes from its own cadence
reporting for the same reason (`cycle_timer.py:388`).

Sync at 19.22 Hz against the 18.22 Hz measured on the AGX is the useful cross-check: the cadence
loss was never jitter, it was `T_a*dt + L` instead of `T_a*dt`, and it is structural to the sync
engine rather than a property of the hardware or the policy.
