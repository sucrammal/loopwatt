# Checkpoint review — LoopWatt — 2026-11-30

Short review. Scope: the Nov 29–30 LIBERO knob session, against the proposal's H1–H4. The
Nov 18 review ([`checkpoint_2026-11-18.md`](checkpoint_2026-11-18.md)) covers everything before it.

## Executive summary

LoopWatt proposes a runtime controller that picks a policy's denoising steps K, execution horizon
T_a and the device power state S per phase, minimising energy per successful task. This session
tested every *free* algorithmic knob in simulation and the free list is now empty: K is degenerate,
and resolution, camera subset and VLM depth each score 0/10 **with the delay removed**, so they
destroy accuracy rather than trading it. The session's real finding is a retraction of its own
earlier one — our asynchronous baseline was mis-specified, and correcting it raised the usable
inference-delay budget from ~100 ms to **~500 ms**, a 5× change. With that fixed, the binding
constraint is *staleness*, not the chunk deadline, which contradicts what both the hardware grid
and this review's predecessor assumed. Three of my own claims from the past two days did not
survive and are retracted below. The honest position is that **no algorithmic knob on this
checkpoint trades accuracy for compute in a way a controller could exploit**, and the next
decision is whether that is a property of SmolVLA or of the task.

## What we set out to prove

From `../LoopWatt-documentation/proposal/proposal.tex` §Hypotheses, verbatim:

> **(H1)** The energy-optimal power state changes with K and T_a, and the optimal (K, T_a, S)
> differs across phases, so independent tuning misses savings. [...] report the per-phase
> decoupling gap `E_decoupled − E_joint`, labeled by which constraint binds (deadline, staleness,
> or neither) [...]
> **(H2)** LoopWatt has lower `E_succ` than baselines 0 and 4, falsified if the 95% bootstrap
> interval on the difference includes zero.
> **(H3)** Its success rate is within a margin δ of Static-Max, with δ fixed from pilot data by
> Nov 23.
> **(H4)** A meaningful share of savings comes from fewer or shorter attempts, so SoC-only
> accounting misranks configurations.

Note that H1 already anticipated "which constraint binds (deadline, staleness, or neither)". That
clause is the one this session answered, and it answered it differently from how the hardware work
had assumed.

## Where each hypothesis now stands

| | status | evidence |
|---|---|---|
| **H1** | **mechanism supported, consequence refuted** | The argmin power state does move across the (K, T_a) grid on both boards. But the gap is 1.0% (AGX) / 2.6% (Nano) against a 0.024 W replicate floor, and sim now shows the deadline — the mechanism by which latency was supposed to couple — **does not bind**. So there is no route left by which the knobs couple enough to pay. |
| **H2** | **untestable as posed** | Needs a knob the controller can turn. None remains free. No bootstrap interval has been computed because no controller has been built. |
| **H3** | **vacuous** | δ was to be fixed from pilot data by Nov 23; it never was. With K=1 winning on every axis, Static-Max *is* the cheapest configuration, so the margin has nothing to constrain. |
| **H4** | **supported, and the clearest positive result the project has** | Failure median 431.1 J / 280 steps vs success median 122.0 J / 75 steps = **3.53×**. Energy per success swings 2.4× across K (172 → 412 J) purely through the denominator. |

## What holds up

**The aligned delay budget is ~500 ms.** `success` here is LIBERO's ground-truth goal predicate —
exact, instantaneous, no dwell, free to evaluate — so unlike every offline proxy this project has
used it cannot mistake a confident wrong action for a right one. Its blind spot is that it is one
task (`libero_spatial[0]`), so it says nothing about generality. n=10 per cell, paired on init
state and sampling noise:

| d (steps, Δt=50 ms) | 0 | 2 | 5 | 7 | 10 | 14 | 20 |
|---|---|---|---|---|---|---|---|
| naive time base | 7/10 | 4/10 | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| **aligned time base** | 7/10 | 7/10 | 6/10 | 7/10 | 6/10 | 0/10 | 0/10 |

Wilson intervals at n=10 are ±~30 points, so individual cells are not separable; what is solid is
the *shape* — flat to d=10, zero at d=14 — and the paired endpoint contrast.

**The constraint is staleness, not the deadline.** Measured, and the decisive test runs backwards:
`d=5, T_a=4` stalls on every chunk and scores **7/10**; `d=14, T_a=20` never stalls and scores
**0/10**. Stalling is nearly free; acting on an observation >10 steps old is fatal.

**K is degenerate, with a mechanism.** 9/7/6/6/7 at K=1,2,4,8,10 synchronously. Across-sample
action sd rises 3.67× with K, the gripper channel 4.2×, within-chunk jerk 2.26×. For a
flow-matching VLA more steps buy sampling variance, not accuracy.

**The prefix is the vision encoder, not the language stack.** `L = prefix + per_step·K`, solved per
cell from two timing points over interleaved rounds: truncating 16 VLM layers to 4 moves the prefix
only **12%** (228 → 201 ms) while `per_step` falls 15.8 → 5.0 ms. This is measured latency on MPS,
so absolute values do not transfer to the Jetson — the *ratios* are the claim.

## What did not survive the audit

Three claims I made in the last two days, retracted:

1. **"Staleness is the binding constraint and the real operating point is already past zero."**
   Artifact of the naive time base. Aligned, the operating point (d=7) is comfortably inside the
   flat region.
2. **"K comes back under delay" (2/10 → 6/10 under RTC).** Artifact of RTC's `LINEAR` guidance
   needing integration steps to act. `ZEROS` at K=1 scores 7/10 — better, at a third the latency.
3. **"The constraint is probably the chunk deadline."** Sweep 4 says the opposite, on both tests.

Also: **sweep 1 ran 9 of its 11 cells.** I edited the shell script while bash was still reading it,
which silently dropped two appended cells, with exit code 0. They were re-run.

## Not as modeled, rather than didn't work

The time-base error is the important entry, and it is a finding about *instrumentation*, not about
the policy. A chunk computed from `obs(s)` lands at `s+d`, so the action for step `s+d` is chunk
index **d**. Executing index 0 replays an action intended for `d` steps ago. Published evaluations
all run synchronously (d=0), where index 0 is correct, so no one has had to get this right — and
the penalty for getting it wrong is 5× the delay budget, silently.

This bears on H1 directly and against it. H1's clause "labeled by which constraint binds" presumed
one of them would. The deadline was the live candidate, because on the Orin Nano `L > T_a × 33.3 ms`
predicted stalls on 96/96 cells with zero disagreements. That prediction was *correct* — stalls do
occur — but sim now shows stalls cost almost nothing. The mechanism survives; the consequence does
not.

## What is blocking the result

- **B1. No free knob trades accuracy for compute.** K is degenerate, latency knobs destroy
  accuracy, T_a is free inside the feasible region. A controller needs a knob with a cost.
- **B2. The deadline does not bind in sim.** It was the coupling channel between the algorithmic
  and power knobs. Without it, H1's 1.0%/2.6% gap has no mechanism left to grow through.
- **B3. n=10 everywhere.** Separating 60% from 90% needs ~24 paired; the d=10→14 boundary deserves
  n≥50. This Mac cannot supply it.
- **B4. Two measurement debts.** The `ZEROS`-equals-plain-sampling argument is read off source, not
  verified numerically; and `RtcPolicy` executes index `d` from step 1 rather than holding the arm,
  a small confound favouring the aligned curve.
- **B5. All power is uncalibrated `tegrastats`; actuator energy in sim is a proxy.** The INA260 rig
  and switching overhead (R3) remain unbuilt, as they have since P1.

## What we plan to do, in order

**Steps 1 and 2 were run the same day. Both gates passed; details in
[`libero_plan.md`](libero_plan.md) ("Steps 1 and 2 of the checkpoint plan, measured").**
B4a is exact — the executed window is bit-identical at K=1 (max abs diff 0.000e+00 over 20 frozen
observations) while the pinned prefix moved by 36, so guidance was live and provably absent from
what we execute. B4b changed no cell by more than 2 successes and d=2 improved, so the head start
was not producing the result; the pre-stated ±1 gate was missed on that one cell, by less than one
binomial sd. Step 2 measured SmolVLA's prefix on the AGX at **185.7 ms** (MAXN, 1300.5 MHz, fp32),
i.e. `L_est` 204 ms → **d=5 at 20 Hz, d=7 at 30 Hz, both inside the flat region**. Vision is 85% of
the prefix on the target hardware too. Steps 3 and 4 below are unchanged and still open.


1. **Clear B4** (desk work, hours). Gate: `ZEROS` at K=1 must match plain sampling at offset `d`
   to within float tolerance on the executed window, on 20 frozen observations; and the aligned
   curve must be unchanged within ±1 success per cell after the arm is held for the first `d`
   steps. If either fails, the 500 ms figure is wrong and everything above it changes.
2. **Re-derive the delay budget on the Jetson** (needs the AGX). Gate: measured `L(K=1)` on the
   AGX, converted to `d`, must land in the flat region (d≤10). If it lands past d=14, latency is
   binding again on real hardware and the knob search reopens with a target.
3. **Boundary at n≥50** (needs the cluster). Gate: locate the d where success crosses 50% to within
   ±2 steps. The budget figure is currently known only to a factor of 1.4.
4. **Decide SmolVLA-or-task** (desk work first, then a retrain). Gate: if a diffusion policy on the
   same task shows success varying with denoising steps — as VADF (arXiv 2604.15938) reports for
   `N_d ∈ [20,40]` — then K's degeneracy is a property of flow matching and the thesis survives
   with a different policy family. If it is flat there too, the knob does not exist on this task.

Steps 1 and 4's desk half come first because both can change the plan before anyone books hardware.

## If those fail

If step 4 shows the knob is absent on the task as well as the policy, the contribution becomes the
negative result plus the instrument: *for flow-matching VLAs the denoising-step knob is degenerate,
latency knobs on a fine-tuned checkpoint are not available at all, and the asynchronous delay budget
is 5× what naive chunking suggests.* That is publishable as a measurement paper and it is honest,
but it is not the controller the proposal promised, and the write-up should say so in the abstract
rather than the limitations.

## Candidate pivots

Each keeps the thesis — spend compute where the task is critical, measured in energy per success.

| pivot | bottleneck it dodges | cost |
|---|---|---|
| **Diffusion policy on LIBERO** | B1: K is degenerate for flow matching specifically; VADF reports `N_d` mattering for diffusion | a retrain, and it reopens the generalisation question |
| **Delay-conditioned or training-time RTC** (arXiv 2512.05964) | B1 and B2 together: makes delay tolerance a *trained* knob with a real cost curve, which restores a trade | a retrain; authors report it beating inference-time RTC specifically at higher delay |
| **Custom insertion task** | B1 via the task: a precision-critical terminal phase should make staleness tolerance vary *across phases*, which is the project's actual claim | demos + fine-tune, 1–2 weeks, and it is out of distribution for the checkpoint |
| **Reframe around the energy objective** | B1 by changing what the controller optimises rather than what it turns. The metareasoning paper (arXiv 2610.23662) found an adaptive budget collapsing to a constant and attributed it partly to "the objective does not reward computational savings" — `E_succ` does | cheap, but it is a claim about objectives, not knobs, and needs the H4 result to carry the paper |

## Open questions for an advisor

1. Is a measurement paper an acceptable outcome for this course project if the controller does not
   materialise? That determines whether step 4 is worth a retrain.
2. Is the time-base correction a publishable finding in its own right, or a bug report? Every
   published VLA evaluation we found runs synchronously, so no one has had to be right about it.
3. H1 was written assuming the deadline or staleness would bind. Sim says staleness binds but the
   deadline does not, and the hardware grid predicted the opposite. Which instrument do we trust
   for the paper — and is the discrepancy itself the result?
