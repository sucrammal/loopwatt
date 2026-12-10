# G-a: does the best memory clock depend on the precision the model runs at?

AGX Orin, SmolVLM2-500M prefix, 2 images, 120 rounds per cell. Grid: dtype {float32, float16}
x EMC {3199, 2133, 666} x GPU {1300, 408}, each group bracketed by an uncapped cell.
`bench/emc_precision_grid.sh`, graded by `analysis/emc_precision.py`.

## Why this experiment exists

ActTune (arXiv:2610.08444) selects a per-call GPU operating point conditioned on the predicted
action. Its Section 3.4 states that "Comparisons use the same memory frequency" — the memory
clock is held at a fixed reference and memory DVFS is never studied. But ActTune's primary knob
is per-layer *precision*, and precision is a memory-traffic knob: 4-bit weights move a quarter
the bytes of 16-bit. So their design fixes the clock that their own knob acts on most directly.
If the best memory clock moves with precision, their lookup table is leaving savings on the
table by construction. This measures whether it moves.

## The result, in one line

**The coupling is real and large in latency, visible in energy, and does not survive the delay
constraint cleanly.** Three findings, in descending order of how much weight they can carry.

## 1. fp16 is 2.8x more sensitive to the memory clock than fp32 (robust)

Latency cost of capping EMC from 3199 to 666 MHz, at GPU 1300:

| dtype | uncapped | capped to 666 | cost |
|---|---|---|---|
| float32 | 185.7 ms | 289.9 ms | **+56.1%** |
| float16 | 48.0 ms | 123.1 ms | **+156.5%** |

This is the finding to quote. The margins are enormous, the drift brackets are 0.0–0.2 ms, and
the direction is mechanistically clear: fp16 compute finishes roughly four times sooner, so the
workload shifts from compute-bound to memory-bound and the memory cap then bites much harder.

**This is the coupling ActTune cannot express.** The sensitivity of the workload to the memory
clock is not a constant to be factored out — it is a function of the precision being swept.

**It is also the opposite of what this script predicted.** Its own header argues fp16 should be
a *weaker* lever than ActTune's W4 because it is a 2x traffic change rather than 4x, so "any
effect we see here is a lower bound". That reasoning treats bytes moved as the whole story and
ignores that fewer bytes per unit of compute is exactly what makes a workload memory-bound. The
gate passes, but the pre-stated direction was wrong and is recorded here as such.

## 2. The energy-optimal cap differs between precisions at GPU 408 (real, thin)

Energy is `P_busy x L`, the quantity the gate names.

| GPU | dtype | argmin EMC | vs uncapped |
|---|---|---|---|
| 1300 | float32 | 2133 | −1.0% |
| 1300 | float16 | 2133 | −0.2% |
| 408 | float32 | **666** | −8.2% |
| 408 | float16 | **2133** | −5.9% |

At GPU 408 the two precisions want different memory clocks. The separating margin on the fp32
side is 276 mJ of 9137 (3.0%), on measured power differences of 1285 mW — five times the 250 mW
INA3221 floor. Every cell is n=1, so this is a difference in measured quantities, not a
difference with an error bar.

## 3. After G-b the argmins still differ — but on 1.5 ms, so it is not a result

G-b is absolute in this project: a cap that costs a delay step is disqualified whatever it
saves, because one step from d=4 lifts the arm-only `E_succ` floor above the reference. Applying
it, the best *legal* cap is 2133 for fp32 and 3199 (no cap at all) for fp16 — still different.

**That separation is knife-edge and must not be quoted.** It exists because fp16 at 2133 lands
at `l_est` 151.5 ms, **1.5 ms past the 150 ms boundary** between d=3 and d=4. The prefix IQR
alone is 0.6 ms and `l_est` adds an *estimated* expert time with its own error. One more
replicate could move it either way. The grader prints `KNIFE-EDGE` on any G-b failure with under
5 ms of margin for exactly this reason.

## What it means for this project

At **GPU 1300 — the clock the canonical operating point runs at** — capping memory is worth at
most 1.0% of prefix energy, inside the noise. The memory knob joins the GPU clock (17.2% of chip
energy the task never sees, +0.4% `E_succ`), sparsity and quantization (no acceleration on this
hardware), and the Nano's EMC sweep (a 25% power cut costing 14.4% *more* energy) as a knob that
does not reach the finished task. **Charge 3 now has four independent demonstrations.**

The ActTune critique survives, but narrowed: their fixed memory clock is a real modelling gap,
and we can show the sensitivity it suppresses is precision-dependent by a factor of 2.8. We
cannot yet show that choosing the memory clock per precision *pays*, because at the operating
clock there is nothing to win, and at the low clock the winner is decided by a delay step with
1.5 ms of margin.

## Scope and caveats

- **Prefix only.** This measures SmolVLM2's prefix, not a full chunk. The `d` column uses
  `l_est`, which adds an estimated action-expert time, so G-b's verdict is about the delay the
  robot would see; the energy column is prefix-only. Different scopes, deliberately.
- **n=1 per cell.** No replicates. Power differences above the 250 mW floor and latency
  differences above a few ms are levels; nothing finer is.
- **fp32/fp16, not W4.** A 2x traffic change against ActTune's 4x.
- **G-c passes.** Uncapped brackets agree to 0.0, 0.1, 0.2 and 0.0 ms, far inside the 300 mW /
  drift tolerance. The run is not contaminated by thermal drift.
- The 2026-12-02 run of this grid is archived on the AGX as
  `results/emc_precision_dec2_mislabelled.csv`. Its `emc1066` cells are really 2133 MHz — the
  kernel snaps — and sit 8–136 mW from their `emc2133` twins, confirming it independently.
