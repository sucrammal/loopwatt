# Orin Nano results

Status as of 2026-12-10. Phase 1 complete; phases 2 and 3 running. Everything below that is
marked MEASURED comes from a committed CSV; everything marked PREDICTED does not exist yet.

## Why the Nano was missing from the accounting

`sim/hw_table.py` carried the comment "smolvla is AGX only for now", so every Nano number in the
project was Diffusion Policy and the board was absent from the E_succ accounting the project is
actually about. The cause turned out to be a bug rather than a decision: `smolvla_feasibility.py`
wrote its rows through a fixed list of the AGX's eight rail columns with
`extrasaction="ignore"`. The `rails()` helper was already board-agnostic and was returning the
Nano's `VDD_IN`, `VDD_CPU_GPU_CV` and `VDD_SOC` correctly — the writer dropped all three
silently, with no error and no empty column to notice. Fixed in `ffa7075`.

## What can and cannot be compared across boards

**Latency transfers.** It is time. A 248 ms inference is 248 ms on any board, and `d` follows from
it by the same `ceil(L / 50 ms)`.

**Power does not.** The AGX reports `AGX_MODULE`; the Nano reports `VDD_IN`, which includes the
carrier board. Different rails, so no watt ratio between the boards means anything. This was
already recorded in `docs/checkpoint_2026-11-18.md` and is restated here because the raw medians
make the Nano look like it wins on power, which is an artifact of the wider rail.

**The Nano cannot be decomposed at all.** It exposes `VDD_CPU_GPU_CV` as one rail carrying CPU
and GPU together. No instrument on that board separates compute from the rest, so the duty-cycle
decomposition that the AGX result rests on — `(P_busy − P_idle) · L` — has no Nano equivalent.
This is a hard instrument limit, not a gap to fill, and it is worth stating in the paper: a good
deal of embedded-robotics work quotes Orin Nano power figures as though it were.

## MEASURED: native SmolVLA, K=1, T_a=10, 2 cameras

`results/smolvla_feasibility_nano.csv`, 120 rows, 8 GPU clocks × {prefix, K=1,2,4,10} × 3
replicates, 0 failures. MAXN_SUPER throughout.

| state | L med (ms) | rep spread | d | success |
|---|---|---|---|---|
| `MAXN_SUPER_gpu918`  | 248.1 | 1.8  | 5 | 62% |
| `MAXN_SUPER_gpu1020` | 250.1 | 5.7  | 6 | 60% |
| `MAXN_SUPER_gpu816`  | 261.2 | 5.5  | 6 | 60% |
| `MAXN_SUPER_gpu714`  | 281.0 | 4.1  | 6 | 60% |
| `MAXN_SUPER_gpu612`  | 293.0 | 11.4 | 6 | 60% |
| `MAXN_SUPER_gpu510`  | 314.3 | 1.5  | 7 | 54% |
| `MAXN_SUPER_gpu408`  | 363.9 | 10.4 | 8 | 52% |
| `MAXN_SUPER_gpu306`  | 424.2 | 22.8 | 9 | 48% |

Two cells are **not quotable** and `analysis/nano_operating_point.py` refuses them rather than
printing them:

- `gpu306` has a 22.8 ms replicate spread, above the 15 ms floor. That board has another user
  logged in, and contention would surface here and nowhere else. The AGX grid is one run per
  cell and could not have detected this at all.
- `gpu306` also lands at `d=9`, which the sim never ran. `success_rate()` interpolates between
  measured points and is flat outside them, so an unmeasured `d` returns a plausible number
  with no warning of its own. Measured `d`: 2, 3, 4, 5, 6, 7, 8, 10, 12, 14.

Note that latency is **not monotonic in clock**: `gpu918` is faster than `gpu1020` (248.1 vs
250.1 ms). The gap is inside the replicate spread, so it is not yet a finding, but it means the
fastest clock is not automatically the fastest state.

**The power columns in that file are not quotable either**, for a reason that has nothing to do
with the Nano: the sweep measures each cell over a 2.6–15.2 s window, which catches the devfreq
ramp. On the AGX that same mistake read idle at 9028 mW where a 20 s window read 7036 — a 28%
error on the exact quantity the duty-cycle bound divides by. `bench/run_rail_grid_nano.sh`
re-measures with 25 s windows under a real SmolVLA K=1 load; until it lands, no Nano energy
number should be quoted.

## MEASURED: the boards compared on latency

| | best K=1 state | L (ms) | d | success |
|---|---|---|---|---|
| AGX Orin, native | `MAXN_gpu1300` | 137.4 | 3 | 74% |
| Orin Nano, native | `MAXN_SUPER_gpu918` | 248.1 | 5 | 62% |

**The Nano runs at 1.81× the AGX's latency on the same workload**, and that is the whole
difference between the two boards here. The AGX lands at `d=3`, inside the flat shelf that ends
at `d=4`, where latency is free. The Nano lands at `d=5`, past it. The 12-point success gap is
not the Nano being a worse accelerator — it is the Nano falling off the shelf.

## MEASURED: the Nano's own operating point

Phase 2 landed, so the power columns are now steady-state over 25 s windows rather than the
sweep's 2.6-15.2 s ones. `analysis/nano_operating_point.py` picks:

**`MAXN_SUPER_gpu612`** — L 293 ms, d=6, success 60%, duty 58.6%, e_chunk 4.193 J,
**E_succ 506 J** (SoC 68.8 + arm 235.0, over p=0.60), arm share 77.4% (modelled).

Set against the AGX's operating point, where the same script reads duty 19.2% and E_succ 355 J:

Both boards run `trt_fp16_expert` at their own optimum, so this is like-for-like. The AGX
numbers come from `analysis/operating_point.py`, which hardcodes `trt_fp16_expert` — every
headline AGX figure in this project is TensorRT, not native.

| | AGX (`trt_fp16_expert`) | Nano (`trt_fp16_expert`) |
|---|---|---|
| state | `MAXN_gpu1300_emccap2133` | `MAXN_SUPER_gpu1020` |
| latency / staleness | 96.2 ms, d=2 | 184.8 ms, d=4 |
| success | 76% | 74% |
| duty cycle | 19.2% busy | **37.0% busy** |
| removable share of SoC energy | 30.2% | 20-37% |
| arm share of E_succ | 70.8% | 78.3% |
| E_succ | 355 J | 339 J |

Both land inside the shelf (d≤4), which is why the success rates are within 2 points despite the
Nano taking 1.92× as long.

The duty cycle is the interesting row: the AGX idles for four fifths of every control window,
which is why so little of its SoC energy is reachable by any kernel, while the Nano is busy for
most of its.

An earlier draft of this file read a larger removable share on the Nano as "the one place a
compute knob should pay better on the smaller board". **That does not survive the like-for-like
comparison below** — once both boards run TensorRT the removable shares are 20–37% (Nano) and
30.2% (AGX), which overlap. The duty-cycle difference is real; the removable-share difference is
not resolved at this board's precision.

### The precision of the removable figure

The steady-state rails carry a standard deviation around 1.1 W against a busy-minus-idle delta
of 4-6 W, because the load is real SmolVLA inference with its own duty cycle inside the sampling
window. Propagated, the removable share is **24-46% of SoC energy, not 35.4%**. The AGX replicate
floor is 0.024 W, roughly fifty times tighter, so this is a Nano-specific limit on precision and
the grader now prints the interval rather than the point estimate.

## MEASURED: TensorRT, and the prediction below was right

Phase 3 built the engine on the Nano and swept it: 120 more rows, 3 replicates, 0 failures.

| dtype | best quotable state | L (ms) | d | success | E_succ |
|---|---|---|---|---|---|
| native | `MAXN_SUPER_gpu612` | 293.0 | 6 | 60% | 506 J |
| `trt_fp16_expert` | `MAXN_SUPER_gpu1020` | 184.8 | **4** | **74%** | **339 J** |

**TensorRT puts the Nano back on the shelf.** Native lands at d=5–6, past the flat region;
TensorRT lands at d=4, the last step inside it. Success goes 60% → 74% and energy per
successful task falls **33%**, from 506 J to 339 J.

So the claim for this board is not "TensorRT is 1.6× faster". It is that **on the Nano,
TensorRT is what keeps the policy on the accuracy shelf** — the same speedup on the AGX merely
moves it from d=3 to d=2, both already inside the shelf, and buys accuracy worth 2 points. The
identical kernel change is worth 14 points on the smaller board and 2 on the larger one, and the
step function is the entire reason.

The prediction written below before the run said ~174 ms, d=4, 74%. Measured: 184.8 ms, d=4,
74%. The latency estimate was 6% optimistic; the staleness bucket and the success rate were
exactly right.

### One cross-board energy claim is safe, in one direction only

Normally none are. But the two rails are biased in opposite directions:

- `AGX_MODULE` omits the 0x41 chip's rail (noted in `bench/rail_split.py`), so it **undercounts**
  the AGX.
- The Nano's `VDD_IN` is the whole module input including the carrier board, so it **overcounts**
  the Nano relative to a module-only figure.

Measured at each board's own TensorRT optimum: Nano busy 12.01 W against AGX busy 27.41 W. Since
`Nano_whole < AGX_partial ≤ AGX_whole`, the inequality survives correcting both rails in the
direction that hurts the Nano. The same holds for the composed figure: **E_succ 339 J on the Nano
against 355 J on the AGX**, with the Nano's being the more inclusive measurement.

What may be said: *the Nano reaches a lower energy per successful task than the AGX, and the
true gap is larger than the measured one.* What may not: any ratio, percentage or "X times less
power". The magnitude stays unquotable no matter how many runs we do.

## The prediction, left in place for the record

TensorRT on the action expert takes the AGX from 137.4 ms to 96.2 ms, a 1.43× speedup, moving it
from `d=3` to `d=2`. If the same speedup transferred to the Nano, 248.1 ms would become ~174 ms —
`d=4`, back **on** the shelf at ~74%.

If phase 3b confirms that, the claim is sharper than "TensorRT is faster": on this board
**TensorRT is not an energy optimisation, it is what keeps the policy on the accuracy shelf.**
That is this project's thesis producing a deployment recommendation rather than a caveat.

It is a prediction. A TensorRT speedup has no obligation to transfer across boards — different
SM count, different memory bandwidth, different kernel selection — and the Nano has 8 GB against
the AGX's 64, so the engine build itself may not even succeed.

## The Nano reproduces the AGX's frontier structure

With steady-state rails on all eight states (the first pass covered four), the three fastest
TensorRT states all land on the same step and are separated only by energy:

| state | L | d | success | E_succ |
|---|---|---|---|---|
| `MAXN_SUPER_gpu1020` | 184.8 ms | 4 | 74% | 339.2 J |
| `MAXN_SUPER_gpu918` | 186.8 ms | 4 | 74% | 338.1 J |
| `MAXN_SUPER_gpu816` | 200.0 ms | 4 | 74% | **337.3 J** |

**The cheapest of the three is the slowest of the three.** Success is identical because `d` is
identical, so the only thing left to choose on is energy, and the extra 15 ms costs nothing. That
is exactly what `analysis/slack_value.py` does on the AGX — spend slack inside the shelf on a
cheaper state — arrived at independently on a different board.

The three are 1.9 J apart, which is **inside the 1.16 W rail sd**, so they are indistinguishable
rather than ranked. The honest statement is that the top of the Nano's TensorRT frontier is flat
across `gpu816`–`gpu1020`, and any of the three is a correct choice. Quoting a winner would be
over-reading the instrument.

The native optimum also moved, from `gpu612` to `gpu918` at 482 J, once `gpu918` had steady-state
power rather than a short-window estimate — which is why the grader refuses short-window cells
instead of ranking them.

## Where the latency actually is, and why that redirects the next optimisation

From `prefix_only` against `chunk_k1` in the committed grids. No new measurement — this was
sitting in the data.

| | total | prefix (SmolVLM encoder) | action expert |
|---|---|---|---|
| AGX, native | 137.4 ms | 87.2 (63.5%) | 50.2 |
| AGX, `trt_fp16_expert` | 96.2 ms | **88.5 (92.0%)** | 7.7 |
| Nano, native | 248.1 ms | 176.2 (71.0%) | 71.9 |
| Nano, `trt_fp16_expert` | 184.8 ms | **176.2 (95.3%)** | 8.6 |

Two things fall out.

**TensorRT on the action expert has finished its job.** It took the expert from 50.2 to 7.7 ms on
the AGX and from 71.9 to 8.6 ms on the Nano — 6.5× and 8.4×. The expert is now 5–8% of total
latency, so every further gain available there is bounded by about 8 ms. The prefix is unchanged
across dtypes on each board (88.5 vs 87.2, and 176.2 vs 176.2), which is also a clean confirmation
that the engine only ever touched the expert, as designed.

**What is left is the vision encoder, and its value depends entirely on which board.** On the AGX
it is worth nothing: d=2 is the shelf floor, so even a free encoder cannot buy accuracy. On the
Nano it is worth two steps of the staircase — 176 of 185 ms is encoder, so a 2× encoder speedup
would land near 97 ms and reach d=2, matching the AGX outright, while further expert work cannot
buy even one step.

The cross-board penalty sits in the same place: **2.02× on the prefix against 1.43× on the
expert.** The Nano is not uniformly slower, it is specifically worse at the vision encoder, which
is consistent with a bandwidth limit — and the Nano has been running at 204 MHz EMC live against
a 3199 MHz ceiling, a knob the sweep never varied.

This is the project's own argument applied to itself: per-inference thinking says optimise the
expert, because that is where TensorRT showed a 6.5× win. Thinking in steps of the staircase says
the expert win was already spent, and the encoder is the only thing left that can move `d`.

## Follow-ups: thermal drift, and an EMC knob that does not exist here

### Thermal drift — a clean negative, and the one that matters for deployment

Every latency figure in this project comes from a window of 15 s or less. Nobody had asked
whether the board holds that for the length of an actual episode, and the operating point has
only 15 ms of margin before `d` steps from 4 to 5, which would cost 12 points of success.

**302 passes over 35 minutes of continuous inference at `MAXN_SUPER_gpu1020`, TensorRT:**

| | |
|---|---|
| latency, first → last | 185.8 → 185.9 ms |
| drift | **+0.10 ms (+0.1%)** |
| within-pass p90−median spread | 0.70 ms |
| `d` | 4 → 4, unchanged |
| margin to `d=5` | 14.1 ms (7.6% of current latency) |

The drift is an order of magnitude inside the measurement floor. **The short windows are not
hiding a thermal effect**, and the Nano holds its operating point for at least 35 minutes under
load — which is the question a deployment actually asks, and the one a benchmark never answers.

### EMC — I was wrong: the knob works, the repo was writing the wrong node

**Retraction.** The previous version of this section said EMC "is not settable on this board".
That is false, and the error was mine. `bench/set_power_state.sh` and `bench/emc_probe.sh` write
the bpmp debugfs pair `mrq_rate_locked` + `rate`, which is rejected with EINVAL on both boards.
The node that works is:

```
/sys/kernel/nvpmodel_clk_cap/emc     # value in Hz; present on AGX Orin and Orin Nano alike
```

It is the node `nvpmodel` caps through itself, and the one `bench/emc_precision_grid.sh` was
already using — which is exactly why October's runs succeeded by hand while nothing in the repo
could repeat them. A knob that never applied and a knob that does not matter produce identical
CSVs, and for a day I read one as the other.

**The kernel snaps, it does not refuse.** This is the part that would have corrupted the labels.
A requested rate is silently moved to the nearest valid DVFS point. Measured on both boards:

| asked | AGX gives | Nano gives |
|---|---|---|
| 2133 | **2133** | **2133** |
| 1600 / 1331 / 1066 / 800 | 2133 | 2133 |
| 665 | **666** | **666** |
| **666** | 2133 | 2133 |
| 408 | 666 | 666 |
| 204 | **204** | **204** |

**Valid points are 204, 666, 2133, 3199 MHz** and nothing else. Note the third row: the snap
rounds *up*, and the point that reads back as "666" is really a shade under 666, so asking for
666 overshoots it onto 2133. **The request that works is 665** — which is why October's tag is
`_emccap665` and not a typo. I hit this live: one arm of the Nano sweep silently re-measured
2133 under a 666 label. So a request is not evidence of a
rate: the tag now carries the value read *back*. The old code would have labelled a 2133 MHz
measurement `_emccap1066` and buried a duplicate of the uncapped grid inside the sweep. One
consequence for old rows: **the AGX's `_emccap665` points are physically 666 MHz**, the same
state this script now tags `_emccap666`.

### The reproducibility gap is closed, end to end

`MAXN_gpu1300_emccap2133` is the canonical operating point — every headline number in this
project is derived from it, including `E_succ` 355 J, L 96.2 ms, d=2 and the 30.2% removable
share. Until now no script in the repo could set it. Verified on the AGX:

```
$ sudo EMC_MHZ=2133 bash bench/set_power_state.sh 0 1300
state: board=NVIDIA Jetson AGX Orin Developer Kit  mode=0 (MAXN)
       gpu=1300MHz (cap 1300)  emc=204MHz live / 2133MHz ceiling  fan_pwm=160
MAXN_gpu1300_emccap2133
```

The tag matches the one the measurements carry, the ceiling reads back at 2133, and `restore`
returns the board to MAXN with EMC unlocked. **The state the paper's central claim rests on can
now be re-created from the repository.**

### And now that it can be set: the EMC knob does not pay

With the write path fixed, the sweep that could not run before ran. Four rates, TensorRT, at
`MAXN_SUPER_gpu1020`, n=1 per cell:

| EMC MHz | L ms | d | P_busy W | E per call J | vs uncapped |
|---|---|---|---|---|---|
| 3199 (uncapped) | 182.9 | 4 | 14.88 | 2.721 | — |
| 2133 | 182.5 | 4 | 14.05 | 2.564 | −5.8% |
| 666 | 278.9 | **6** | 11.16 | 3.114 | **+14.4%** |
| 204 | 719.2 | **15** | 8.21 | 5.904 | **+116.9%** |

**The knob is real and it is large — in the wrong direction.** Dropping to 666 MHz cuts busy
power by a quarter (3.72 W, **8.96× the 0.42 W median rail sd**, so comfortably a level) and
still *costs* 14.4% more energy per call, because latency rises 52% and the chip stays on for
all of it. It also pushes `d` from 4 to 6, which the pre-stated G-b gate in
`bench/emc_precision_grid.sh` disqualifies outright: one step from d=4 lifts the arm-only
`E_succ` floor above the reference, so no power saving on this board buys back a step.

**The only cap that holds `d` saves nothing we can measure.** 2133 MHz is latency-neutral
(182.5 vs 182.9 ms) and reads 0.83 W lower — but that is **exactly 2.00× the rail sd at n=1**,
so "−5.8%" is not a quotable point estimate. It is also unsurprising: tegrastats shows this
workload's own peak EMC is already 2133 MHz at 23% utilisation, so capping *at* its peak should
do little by construction.

### The cross-board reproduction

The same cap, on two different SoCs, with two different rail definitions:

| | uncapped | at ~666 MHz | cost |
|---|---|---|---|
| AGX Orin, `emccap665` | 96.2 ms | 146.0 ms | **+51.8%** |
| Orin Nano, `emc666` | 182.9 ms | 278.9 ms | **+52.5%** |

**0.7 percentage points apart.** Latency is the quantity that transfers between boards, and this
is the cleanest cross-board agreement in the project. It confirms the prefix really is
memory-bandwidth-sensitive — a 3.2× bandwidth cut buys a ~52% slowdown on both.

That sensitivity is exactly what makes the knob useless. **This is a third independent knob
landing on Charge 3.** The GPU clock saves 17.2% of chip energy the task never sees (+0.4%
`E_succ`); sparsity and quantization do not accelerate on this hardware; and memory DVFS either
does nothing measurable or costs more than it saves. On an edge SoC running a VLA, there is
very little energy to win by tuning the chip, and we have now shown it three ways.

One caveat on scope: this sweeps EMC at a single dtype. `bench/emc_precision_grid.sh` was
written to test whether the *best* EMC rate moves with precision (its gate G-a), which is the
sharper question about ActTune's fixed memory clock. That experiment is still unrun.


The fallback is therefore not needed, but it was computed and is worth recording: re-anchoring
to the uncapped `MAXN_gpu1300` would have cost +2.5 ms and +1.55% `E_succ` (355.0 → 360.5 J,
removable 30.2% → 28.9%) with **d and success unchanged at 2 and 76%**. No argument in the
project depended on the cap.

## Provenance

| file | what | status |
|---|---|---|
| `results/smolvla_feasibility_nano.csv` | native + TensorRT, 8 clocks × 5 runs × 3 reps | MEASURED, 240 rows |
| `results/rail_split_nano_steady.csv` | 25 s steady-state rails, SmolVLA K=1 load | MEASURED, 48 rows, all 8 states |
| `results/nano_thermal_drift.csv` | 35 min continuous load at the TRT operating point | MEASURED, 604 rows |
| `results/smolvla_emc_nano.csv` | EMC sweep | FAILED, knob not settable on this board |
| `results/rail_split_nano.csv` | CPU-only rail bracket, Dec 1 | MEASURED, 12 rows |
| `results/chunk_bench.csv` | Diffusion Policy, both boards | MEASURED, 136 Nano rows |

Graders: `analysis/nano_operating_point.py` composes E_succ and refuses contaminated,
interpolated or short-window cells. Run it after every phase.
