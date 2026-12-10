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

## MEASURED: the Nano's own operating point (native)

Phase 2 landed, so the power columns are now steady-state over 25 s windows rather than the
sweep's 2.6-15.2 s ones. `analysis/nano_operating_point.py` picks:

**`MAXN_SUPER_gpu612`** — L 293 ms, d=6, success 60%, duty 58.6%, e_chunk 4.193 J,
**E_succ 506 J** (SoC 68.8 + arm 235.0, over p=0.60), arm share 77.4% (modelled).

Set against the AGX's operating point, where the same script reads duty 19.2% and E_succ 355 J:

| | AGX (`trt_fp16_expert`) | Nano (`native`) |
|---|---|---|
| duty cycle | 19.2% busy | **58.6% busy** |
| removable share of SoC energy | 30.2% | 24-46% |
| arm share of E_succ | 70.8% | 77.4% |
| E_succ | 355 J | 506 J |

The duty cycle is the interesting row. The AGX idles for four fifths of every control window,
which is why so little of its SoC energy is reachable by any kernel. The Nano is busy for most
of its window, so a larger share of its compute energy is in principle removable. **That is the
one place where a compute knob should pay better on the smaller board** — and it is a
within-board statement on each side, so it survives the rail incomparability.

It is also not like-for-like yet: the AGX row is TensorRT and the Nano row is native PyTorch.
Phase 3b fixes that.

### The precision of the removable figure

The steady-state rails carry a standard deviation around 1.1 W against a busy-minus-idle delta
of 4-6 W, because the load is real SmolVLA inference with its own duty cycle inside the sampling
window. Propagated, the removable share is **24-46% of SoC energy, not 35.4%**. The AGX replicate
floor is 0.024 W, roughly fifty times tighter, so this is a Nano-specific limit on precision and
the grader now prints the interval rather than the point estimate.

## PREDICTED, and the point of phase 3

TensorRT on the action expert takes the AGX from 137.4 ms to 96.2 ms, a 1.43× speedup, moving it
from `d=3` to `d=2`. If the same speedup transferred to the Nano, 248.1 ms would become ~174 ms —
`d=4`, back **on** the shelf at ~74%.

If phase 3b confirms that, the claim is sharper than "TensorRT is faster": on this board
**TensorRT is not an energy optimisation, it is what keeps the policy on the accuracy shelf.**
That is this project's thesis producing a deployment recommendation rather than a caveat.

It is a prediction. A TensorRT speedup has no obligation to transfer across boards — different
SM count, different memory bandwidth, different kernel selection — and the Nano has 8 GB against
the AGX's 64, so the engine build itself may not even succeed.

## Provenance

| file | what | status |
|---|---|---|
| `results/smolvla_feasibility_nano.csv` | native grid, 8 clocks × 5 runs × 3 reps | MEASURED, 120 rows |
| `results/rail_split_nano_steady.csv` | 25 s steady-state rails, SmolVLA K=1 load | MEASURED, 24 rows, 4 states |
| `results/rail_split_nano.csv` | CPU-only rail bracket, Dec 1 | MEASURED, 12 rows |
| `results/chunk_bench.csv` | Diffusion Policy, both boards | MEASURED, 136 Nano rows |

Graders: `analysis/nano_operating_point.py` composes E_succ and refuses contaminated,
interpolated or short-window cells. Run it after every phase.
