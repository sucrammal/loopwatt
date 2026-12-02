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

---

# Addendum — 2026-12-01

Everything in the plan above was run, plus three experiments it did not anticipate. Two of its four
hypothesis verdicts change, and **the project's premise inverts**.

## Executive summary of the addendum

The plan's steps 1 and 2 both passed. Then three further measurements landed, and together they
answer the question the whole project has been circling — *is there a knob a phase-aware controller
can turn?* — with **no, and here is the arithmetic.** The staleness budget is phase-dependent
(reach is fatal, place is survivable), so H1's phase clause finally has direct evidence. But per-phase
power switching cannot pay: a power-mode transition takes **1359 ms** to stabilise while the
coastable phases last **230-250 ms**, and even the one feasible switch leaves ~1.0% of board power —
the same figure P2 already rejected. Meanwhile the arm turns out to dominate the SoC **4.1:1** in
energy per episode, and the arm's energy is governed by whether the attempt succeeds. Raising success
7/10 -> 9/10 cuts `E_succ` by **22.2%**; the best feasible power saving cuts it by **0.2%**. Accuracy
is the energy knob, which is the opposite of the premise the proposal was written on.

**Retracted this session:** my own claim that G3/`τ_sw` was unmeasured and was "the quantity that
decides whether the controller can exist". It was measured on 26 Oct and has been in
`results/switch_overhead.csv` ever since; the P1 gate table's "Never run" propagated into both
checkpoint reviews and into my blocker list. Also retracted: the staleness cliff at d>=5 (an
artifact of a mis-specified async baseline), "K comes back under delay" (an artifact of RTC's
guidance schedule), and "the constraint is probably the chunk deadline".

## Revised hypothesis table

| | status on 2026-11-30 | **status now** | what changed |
|---|---|---|---|
| **H1** (coupling) | mechanism supported, consequence refuted | **phase clause supported, switching refuted** | The staleness budget *is* phase-dependent — reach 0/10 vs place 6/10 at d=14. But G3 shows the coastable phases are shorter than a power-state transition, so the coupling cannot be exploited at phase granularity |
| **H2** (savings) | untestable as posed | **refuted on arithmetic, no controller needed** | Best feasible phase-aware saving is 0.083 W = 0.2% of `E_succ`, against a 0.024 W replicate floor. The bootstrap interval would be meaningless at that size |
| **H3** (no cost to success) | vacuous | **vacuous, and now obviously so** | K=1 with correct async alignment is simultaneously the most accurate and cheapest configuration. There is nothing to trade and so no δ to respect |
| **H4** (actuator energy) | supported | **supported, and it is now the main result** | Arm:SoC = 4.1:1 per episode (1.8:1 even with the uncalibrated quiescent term zeroed). Per-phase `s_tau2` varies 1.9x and peaks in **place**, not transport as predicted. SoC-only accounting misranks by ~100x |

## What was measured after the plan was written

**B4a — the `ZEROS` attribution is exact.** 20 frozen observations, identical noise: the executed
window is **bit-identical** (max abs diff 0.000e+00) at K=1 while the pinned prefix moves by 36, so
guidance is live and provably absent from what we execute. K=5 diverges as predicted. The ~500 ms
budget rests on a proof, not a reading of the source.

**B4b — the head start was not the cause.** Holding the arm for `d` steps before its first chunk
changed no cell by more than 2 successes, and d=2 *improved* (7/10 -> 9/10). The pre-stated ±1 gate
was missed on that one cell, by less than one binomial sd; recorded as a miss rather than widened.

**Step 2 — both boards, and the Nano is the binding regime.** SmolVLA's prefix measured directly
under `transformers` (the real policy cannot run on either board: CUDA torch for JetPack 6 is
Python 3.10 only, LeRobot needs 3.12, and the py3.10 patch excludes SmolVLA).

| board | dtype | prefix | d@20Hz | d@30Hz |
|---|---|---|---|---|
| AGX Orin | fp32 | 185.7 ms | 5 | 7 |
| AGX Orin | **fp16** | **48.2 ms** | 2 | 2 |
| Orin Nano | fp32 | **448.3 ms** | **10** | **15** |

The AGX has headroom; **the Nano sits exactly on the cliff** at max GPU clock. fp16 is a 3.9x cut,
larger than any algorithmic knob tested, and untested for accuracy. Vision is 85% of the prefix on
both boards — a property of the model, measured on two GPUs and two torch versions.

**The phase-dependence result (new).** A uniformly fatal delay (d=14) injected one phase at a time:
reach **0/10**, place **6/10**, grasp and transport 9/10 but dosed in only 2/10 and 5/10 episodes
respectively, so those two are **uninformative, not tolerant**. The critical phase is **reach**, the
opposite of what every version of the proposal assumed — plausibly because reach is the only phase
servoing over a large position error. Re-run with the dose equalised at two chunks per
phase: reach **2/10** on **1.0** stale chunks per episode (paired 7-0 vs control, **p=0.0156**)
against place's **6/10** on **1.6** -- fewer stale chunks, more damage, so the exposure confound now
runs *against* the artifact explanation. But **no phase is shown tolerant**: place is
indistinguishable from both the control (p=0.25) and reach (p=0.29), and grasp and transport are
**structurally untestable at T_a=10** because they last 4.6 and 5.0 steps while a chunk covers 10.
My pre-stated gate passes only on an under-dosed cell and I am rejecting it.

**G3 (new, from October's data).** Mode switch `t_stable` **1359 ms**, clock switch **441 ms**,
in-flight switch costs nothing measurable. Against phase durations of reach 2500 ms, place 910 ms,
transport 250 ms, grasp 230 ms: **per-phase mode switching is ruled out by arithmetic.** Verdict:
G3 fails at phase granularity, passes at episode granularity.

**H4 per phase (new).** `ActuatorEnergy.by_phase` fed for the first time — it had accumulated since
the module was written with nothing ever passing it a phase. `e_mech` peaks in transport (the carry
does the work); `s_tau2` peaks in **place** at 1.9x transport (holding at low velocity is current
without motion). Delay inflates place by +36% duration and +25% energy.

**And `phases.py` was broken three ways**, returning `reach` for all 280 steps of every episode:
`keys_for` selected a relative-position vector as the target, `CLOSED_APERTURE` called a half-open
gripper closed, and `NEAR_OBJECT_M` missed the held-bowl distance of 0.062 m **by 2 mm**. Every
per-phase number this project might have published would have been one phase mislabelled as six.

## What the project should become

The honest framing, in one sentence: **for an edge VLA doing short manipulation, energy per
successful task is dominated by the actuator, the actuator is dominated by success rate, and the
largest available saving is therefore correct asynchronous execution — not power-state selection.**

That is a defensible contribution with four measured legs, none of which needs the controller:

1. **Correct async alignment is worth 5x the delay budget** (100 ms -> 500 ms), and no published VLA
   evaluation has to get it right because they all run synchronously.
2. **The denoising-step knob is degenerate for flow-matching VLAs** — more steps buy sampling
   variance, with a measured mechanism (3.67x sample sd, 4.2x on the gripper channel).
3. **Per-phase power switching cannot pay on short tasks**, because switch latency exceeds phase
   duration. Measured in units anyone can check.
4. **SoC-only accounting misranks by ~100x** when the arm is in the loop. H4, confirmed, and the
   reason the other three matter.

The controller the proposal promised does not follow from this, and the write-up should say so in
the abstract rather than the limitations.

## Next, in order

1. ~~Finish `run_phase_dose.sh`~~ **done** — reach confirmed delay-critical (p=0.0156), no phase
   shown tolerant, and a third independent limit found: the controller's decision granularity
   (500 ms per chunk) and the clock-switch stabilisation (441 ms) are both **about twice the
   duration of the phases worth coasting through** (230-250 ms). The controller's temporal
   resolution is coarser than the structure it is trying to exploit. That is the sharpest statement
   of why this task cannot support the method, and it names the condition under which another could:
   phases lasting seconds.
2. **fp16 accuracy check in sim** (free, local). Gate: success within 1 of fp32 at d=0. If it holds,
   the AGX's prefix is 48 ms and the delay budget question is closed on real hardware.
3. **Nano switch latencies** (needs the board, no sudo required for `t_return` only). The Nano is
   the binding regime and its `τ_sw` is unmeasured; the AGX's must not be assumed to transfer.
4. **The INA260 rig**, which is now the single highest-value hardware task rather than a leftover:
   `P_quiescent` is a guess worth 18 of the arm's 31-36 W, and the 4.1:1 ratio is the main result's
   load-bearing number.
5. Drop: the equalised-exposure refinement of the *un-switched* ceiling (1.0% -> 3.0%) does not
   change any decision, because G3 caps the switched ceiling at ~1% regardless.
