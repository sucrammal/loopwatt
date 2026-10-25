# P1 results: on-arm trials and the async engine

What the arm actually did, and what the runtime work measured. The hardware grid (R2) and the gate
outcomes it settles live in [`P1_guide.md`](P1_guide.md) §4; the training-side diagnosis that follows
from the failures below is in [`retrain_brief_v2.md`](retrain_brief_v2.md).

## G5 success-rate log (10-trial blocks)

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

Every block shares the same failure mode: pick and approach succeed, mating fails. That is exactly
the phase corrupted by training on padded targets — DP was regressing copy-held padding on the
windows anchored at the end of each episode, because `do_mask_loss_for_padding` defaults to `False`.
Correcting `drop_n_last_frames` alone does **not** fix it; see
[`retrain_brief_v2.md`](retrain_brief_v2.md) for the derivation and the other three config bugs.

So the retrain is the main lever on G5, and no runtime knob is expected to close a 30% -> 60% gap by
itself.

## Offline quality profile: K is nearly free, delay and dataset size are not

`analysis/k_sweep.py` replays recorded demos through `loopwatt/loopwatt_peg_diffusion_h64`, swapping
DDIM in at K in {4, 8, 16, 32} against DDIM-100 as the reference, every K starting from the same
initial noise. Unlike the v1 sweep this one has a **true held-out set**: that checkpoint's
`train_config.json` lists 60 episodes, excluding exactly {4, 17, 30, 43, 56}, which are the episodes
the sweep evaluates. `results/k_sweep_h64*.csv`.

Normalized mean absolute action error vs the recorded demo, at d=0, T_a=16:

| | K=4 | K=8 | K=16 | K=32 | K=100 |
|---|---|---|---|---|---|
| held-out {4,17,30,43,56} | 0.1482 | 0.1473 | 0.1471 | 0.1471 | 0.1472 |
| training {5,18,31,44,57} | 0.0518 | — | 0.0461 | — | 0.0470 |

**K barely matters.** Going from K=4 to K=32 — 8x the denoising compute — improves action error by
0.7% on held-out episodes. Denoising fidelity itself does improve as expected (`denn` falls 0.025 ->
0.004), so the sampler is working; it is just that the remaining error is policy error, not sampling
error. **Delay is what costs:** on the same held-out episodes, d=0 -> d=5 is +21% and d=0 -> d=8 is
+32%.

That pair is the central input to the controller, and it points the same way the trial blocks did:
spend the budget on cutting `d` (the TensorRT U-Net hybrid, async execution), not on raising K. It
also means K is a *cheap* knob to lower in non-critical phases, which is what LoopWatt wants to
exploit — though with error this flat in K, the K axis may end up carrying less of the savings than
the proposal assumed, and S and T_a more.

**The 3.2x train/held-out gap is the bigger problem.** The policy fits episodes it trained on about
three times better than ones it did not, and the gap is global rather than localized to the phase
that fails:

| phase | held-out | training | ratio | n |
|---|---|---|---|---|
| approach | 0.1533 | 0.0452 | 3.39x | 158/181 |
| grasp | 0.1533 | 0.0706 | 2.17x | 25/25 |
| transport | 0.1119 | 0.0381 | 2.94x | 38/55 |
| insert | 0.1182 | 0.0296 | 3.99x | 61/73 |
| release | 0.2203 | 0.0515 | 4.28x | 13/11 |
| **all** | **0.1471** | **0.0461** | **3.19x** | 413/436 |

Read the per-phase rows cautiously — `release` has n=13 against n=11 and `grasp` n=25 — but the
aggregate is over 413 and 436 frames and the direction is consistent across all five phases. A
60-episode training set is the likely binding constraint, which qualifies the retrain brief's step
advice: more steps on this much data may deepen the overfit rather than fix the failures. Worth
re-running this sweep against the v2 checkpoints, where the dataset is 76 episodes and the padding
loss is masked, before concluding the config bugs were the whole story.

`analysis/latency_vs_k.py` separately confirms L is affine in K (`18 + 27·K` ms, R^2 = 1.00, on an
M3 Pro via MPS), i.e. the DDIM step count is the only thing driving inference cost. That is a Mac
cross-check of the shape, not a Jetson number — use `results/chunk_bench.csv` for the board.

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

Measured on the AGX (CUDA, MAXN, 300 ticks at a nominal 30 Hz, no robot), with the harness
reproducing LeRobot's own pacing -- deadline from each tick's own start, so an overrunning tick is
never clawed back (`cycle_timer.py:379`):

| policy | engine | K | L_med | d | sync Hz | async Hz | slack floor | steady stalls |
|---|---|---|---|---|---|---|---|---|
| DP | PyTorch | 8 | 338.7 ms | 11 | **18.86** | **29.92** | 5 / 16 | 0 |
| DP | TRT U-Net hybrid | 16 | 128.4 ms | 4 | 25.67 | 29.92 | 12 / 16 | 0 |
| ACT | PyTorch | n/a | 90.7 ms | 3 | 27.39 | 29.46 | 6 / 16 | 0 |

All three hold the nominal rate under the async engine with zero steady-state stalls. The stalls
each run does report are the one-off cost of filling the first chunk, which LeRobot excludes from
its own cadence reporting for the same reason (`cycle_timer.py:388`).

Three things to take from this.

**The sync penalty is confirmed, not modelled.** DP K=8 under the sync engine runs at 18.86 Hz here
against the 18.22 Hz the real rollout reported on the arm. The cadence loss was never jitter; it is
`T_a*dt + L` instead of `T_a*dt`, structural to the sync engine rather than a property of the
hardware, the policy or the scene.

**ACT was never latency-bound.** At 90.7 ms it clears the budget even synchronously, at 27.4 Hz.
So its 0/10 cannot be blamed on timing, which leaves the config defects in
[`retrain_brief_v2.md`](retrain_brief_v2.md) -- `chunk_size=32` against a default of 100, and 50k steps against a
default of 100k -- as the explanation.

### The first async engine was wrong, and the metrics hid it

The engine above appended each landing chunk behind the remainder of the previous one and kept the
buffer full, so every action waited a full buffer depth before being sent. On hardware the arm
tracked fine through the slow approach and then oscillated violently once it was carrying the peg:
a delay-induced limit cycle. Measured afterwards at TensorRT K=16:

| | min | median | max |
|---|---|---|---|
| append (broken) | 171 ms | **769 ms** | 1040 ms |
| sync, for reference | 129 ms | 379 ms | 629 ms |

Twice as stale as the engine it replaced, while cadence read 29.92 Hz with zero stalls. **Cadence
and starvation are blind to this**, which is the real lesson: the harness measured the thing that
was easy to measure rather than the thing that destabilises an arm.

The fix is to splice rather than append -- a landing chunk replaces the buffer and drops its first
`d = ceil(L/dt)` actions, so the buffer holds `chunk[d : d+T_a]`. That is the proposal's own
constraint, `T_a + d <= horizon - (n_obs_steps - 1)`, and it is why the constraint was in the
proposal to begin with.

After the fix, same board, same checkpoint, 300 ticks:

| engine | eff Hz | stalls | staleness min/med/max | jump med | jump p99 |
|---|---|---|---|---|---|
| sync | 25.69 | 0 | 148 / 398 / 648 ms | 1.905 | 26.45 |
| asyncchunk | **29.91** | 0 steady | 167 / 385 / 602 ms | 1.857 | 23.90 |

Staleness now matches sync, the cadence loss is gone, and the command-to-command jump is marginally
*smaller* than sync's. Three checks guard the class of bug: `--selftest` compares the spliced
commands against the sync engine's and requires them to be bit-identical (measured 0.000e+00 across
16 actions at an 81-unit action scale), staleness is reported against its `L + (T_a-1)*dt` bound,
and the jump is measured at the engine output so the two engines are directly comparable.

The ~25-unit jump at the p99 appears in **both** engines. It is the seam between consecutive chunks,
inherent to chunked execution, and it is exaggerated here because a frozen test scene makes the
policy re-predict the same opening trajectory every time so each boundary rewinds along it. It is
not a property of splicing. Smoothing that seam is what RTC's guided mode buys, at the cost of a
backward pass per denoising step and the TensorRT engine.

**The hybrid is slower than predicted.** The estimate was ~92 ms for TRT K=16, extrapolated from
the horizon-64 full-TensorRT grid as `21 + 4.48*K`. The measured 128.4 ms implies ~8 ms per
denoising step rather than 4.5. Two reasons: the horizon-32 engine is not 2x faster than the
horizon-64 one because the U-Net is weight-memory-bound, not sequence-bound, and the hybrid pays a
PyTorch/TensorRT handoff on each of the K steps that full-TensorRT does not. It is still
comfortably feasible (d=4, slack floor 12 of 16), but the per-step figure to use in the H1 map for
the hybrid is ~8 ms, not 4.5.
