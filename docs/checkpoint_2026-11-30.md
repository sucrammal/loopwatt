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
the same figure P2 already rejected. Meanwhile the arm turns out to dominate the SoC **4.1:1** **[SUPERSEDED 2026-12-02: recomputed on steady-state power this is 3.00:1, and 1.26:1 with the quiescent term zeroed. See checkpoint_2026-12-02.md. Do not quote 4.1:1.]** in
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
| **H4** (actuator energy) | supported | **supported, and it is now the main result** | Arm:SoC = 4.1:1 per episode (1.8:1 with quiescent zeroed). **SUPERSEDED 2026-12-02: 3.00:1 and 1.26:1 on steady-state power.** Per-phase `s_tau2` varies 1.9x and peaks in **place**, not transport as predicted. SoC-only accounting misranks by ~100x |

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
   `P_quiescent` is a guess worth 58% of the arm's per-episode joules, and the arm:SoC ratio (3.00:1 as of 2026-12-02) is the main result's
   load-bearing number.
5. Drop: the equalised-exposure refinement of the *un-switched* ceiling (1.0% -> 3.0%) does not
   change any decision, because G3 caps the switched ceiling at ~1% regardless.

---

## Addendum, 2026-12-01: the headline experiment, and what the 500 ms is worth

Two results, both desk-checkable. The first replicates the session's main finding at a seed it had
never seen; the second prices the budget that finding created.

### 1. The async time base, replicated at n=20 on a fresh seed

`sim/run_headline.sh` -> `sim/results/headline.csv`. Three cells, 20 episodes, **seed 2000** (every
earlier aligned/naive table used 1000, so re-running that seed would have tested the harness rather
than the finding; `episode_index` selects the init state, so a new seed keeps the same 20 initial
conditions and redraws only the policy's sampling noise). All three gates were written into the
script before the run.

| cell | success | rate | 95% Wilson | `E_act`/success | steps/ep |
|---|---|---|---|---|---|
| A sync, d=0 (ceiling) | 15/20 | 75% | [53.1%, 88.8%] | 257 J | 128.7 |
| B naive, d=10 | **0/20** | 0% | [0.0%, 16.1%] | **inf** | 280.0 |
| C aligned, d=10 | **10/20** | 50% | [29.9%, 70.1%] | **543 J** | 185.3 |

Paired n=20, C-only wins 10, B-only wins 0, **exact McNemar p=0.0020**. Gates were B <= 2/20
(got 0), C >= 9/20 (got 10), p < 0.05 (got 0.0020). All pass.

Cells B and C differ in the **chunk index only**. C uses `--rtc guided --rtc-schedule ZEROS`, which
`sim/verify_zeros.py` showed is bit-exact against plain sampling at K=1 (max abs diff 0.000e+00 over
20 frozen observations) — no guidance, no extra compute, no retrain. d=10 is the Orin Nano's measured
operating point (SmolVLA fp32 prefix 448.3 ms at 20 Hz, GPU already at max clock), so this is the
board where the index decides whether the policy runs at all.

Stated in the project's own metric: the naive cell burns **8677 J of actuator energy across 20
episodes and produces nothing**. `E_succ` goes from infinite to 543 J for a one-line indexing change.
That is larger than every power knob measured in this project combined, and it is free.

C's 10 stalls/episode are the initial hold (`RtcPolicy.warmup_hold()` returns d), once per episode,
not missed deadlines — at d=10, T_a=10 the per-chunk stall is `max(0, d - T_a) = 0`.

### 2. What the 500 ms budget is worth in watts

`analysis/slack_value.py` against `results/smolvla_feasibility.csv` — the one file that measured
SmolVLA latency **and** AGX module power on the same cells. Metric is energy per chunk,
`P_busy*L + P_idle*(T_chunk - L)` over a 500 ms period, because busy watts alone rank these states
wrongly: a slow clock stretches the memory-bound prefix, so busy power *falls* while energy rises.

| budget | d@20Hz | cheapest state | L | `P_busy` | E/chunk |
|---|---|---|---|---|---|
| 100 ms | 2 | `MAXN_gpu1300_emccap2133` trt_fp16_expert | 96.2 ms | 27.41 W | 6.0420 J |
| 200 ms | 4 | `MAXN_gpu408` trt_fp16_expert | 178.2 ms | 14.32 W | 5.0050 J |
| 300 ms | 4 | *same* | — | — | 5.0050 J |
| 500 ms | 4 | *same* | — | — | 5.0050 J |

**The budget buys 17.2% of chunk energy (+2.07 W mean) — and only the first 80 ms of the 400.** The
frontier saturates at L=178 ms; no slower state is cheaper, so slack past ~180 ms has no buyer on
this board. The mechanism: at the winning state the board is idle 322 of 500 ms and **idle is 49% of
chunk energy** (`P_idle` = 7.62 W). No latency knob reaches the idle floor. This is P1's G2 plateau
restated in the latency currency.

**The 17.2% is a different quantity from the 1.0% that closed the controller, and the contrast is
the argument.** 1.0% was `E_decoupled - E_joint`: what a *controller* adds over static tuning.
17.2% is what *static* tuning gains when the budget grows. At 2.07 W it is 86x the 0.024 W
replicate floor, so unlike the decoupling gap it is resolved. The controller was worth 1%; the
budget is worth 17%.

**Caveats, both load-bearing.** `smolvla_feasibility.csv` is **n=1 per cell** — the sign is safe
against a 0.024 W floor, the magnitude is not quotable to three figures without replicates. And
`AGX_MODULE` is uncalibrated tegrastats (G6 never cleared), so the watts are a consistent relative
scale, not absolute truth.

### 3. The one measurement this opens, and it is cheap

The largest remaining lever is the **board**, not the clock, and alignment is what puts it in play.
The Nano is only a candidate at d=10, and d=10 is 0/20 naive and 10/20 aligned. Rough scale: Nano
median 8.60 W on `VDD_IN` (whole carrier) against AGX 12.45 W on `AGX_MODULE` (module only) — the
Nano is cheaper even measured on the more inclusive rail. But **that is the diffusion policy, and
Nano SmolVLA power is unmeasured**: `results/smolvlm_prefix.csv` holds exactly one Nano row, fp32
latency with no power column. One short bench run on `loopwatt-nano` closes it, and it now outranks
items 2-4 below.

---

## Addendum 2, 2026-12-01: the n=50 boundary sweep, and the coupling it exposes

Mikul's boundary sweep (`mikul/hw-sim`, n=50/point, aligned time base) supersedes every staleness
number taken at n=10, including the "~500 ms budget".

| d | 2 | 3 | 4 | 5 | 8 | 10 | 12 | 14 |
|---|---|---|---|---|---|---|---|---|
| success /50 | 38 | 37 | 37 | 31 | 26 | 22 | 11 | 2 |
| rate | 76% | 74% | 74% | 62% | 52% | 44% | 22% | 4% |

**Flat only to d=4 (~200 ms), then falling steadily, crossing 50% near d=9 (~450 ms).** The n=10
sweeps read flat to d=10 because 6/10 and 7/10 are indistinguishable at that n — exactly the failure
mode CLAUDE.md's "report n and an interval on every rate" rule warns about, and it bit us.

Independently confirmed in `sim/results/headline.csv`: a **successful** episode costs the same
whatever the delay (78.2 steps / 127.3 J of arm energy at d=0 against 80.7 / 124.7 at d=10), while a
failure costs 280-290 steps and ~400 J. Delay does not make attempts more expensive; it makes more
of them fail. That is H4's mechanism in one line.

### This is the coupling, and it runs through accuracy

`analysis/e_succ_frontier.py` prices every AGX power state in `E_succ` by composing the measured
success curve with the measured latency and power. Three metrics, three different winners:

| tuned on | winning state | L | d | success | `E_succ` |
|---|---|---|---|---|---|
| busy watts | `MODE_50W_gpu408` native | 237.9 ms | 5 | 62% | **502 J** |
| energy per chunk | `MAXN_gpu408` trt_fp16_expert | 178.2 ms | 4 | 74% | 357 J |
| **energy per success** | `MAXN_gpu1300_emccap2133` trt_fp16_expert | 96.2 ms | 2 | 76% | **355 J** |

**Tuning on watts costs 41% of `E_succ`.** That is H4 — "SoC-only accounting misranks
configurations" — measured, in the proposal's own metric, with both halves of the energy. P2 dropped
H4; it is the project's largest surviving result.

The SoC is only **28%** of a successful attempt (48 J of 173 J), which is why the misranking is so
large: a clock choice worth 1.04 J/chunk moves success by 12 points, and 12 points of success is
worth far more than the watts.

**Correction to this document's Addendum 1.** It reported that a 500 ms budget buys 17.2% of chunk
energy over a 100 ms budget. In `E_succ` that saving is **entirely cancelled**: `MAXN_gpu408` is
17.2% cheaper per chunk and 0.4% *worse* per success, because 178 ms is d=4 and d=4 costs 5.8%
against d=2. The chunk-energy frontier was the wrong frontier. The latency budget is not a thing to
spend; it is a thing to stay well inside.

### The exchange rate, which is what prices every hardware knob

From the `E_succ` optimum at d=2 (96.2 ms):

| spend | new d | success | `E_succ` |
|---|---|---|---|
| +50 ms | 3 | 74% | +5.8% |
| +100 ms | 4 | 74% | +5.8% |
| +200 ms | 6 | 59% | **+63.0%** |

So a hardware knob may spend about **100 ms** of latency for a mid-single-digit `E_succ` penalty,
and nothing beyond that. Any knob trading more than ~100 ms for watts is a net loss on this task.

### H1, in the right metric: mechanism yes, magnitude no

Does the `E_succ`-optimal state move with K? Yes — four distinct winners across K ∈ {1, 2, 4, 10}
(`gpu1300_emccap2133`, `gpu408`, `MODE_50W_gpu612`, `gpu816`). Legitimate to compute from one
success curve only because K's accuracy-degeneracy is itself a measured finding here, which makes K
a pure latency knob.

But the spread across those four winners is 355-380 J, about **7%**, and K=1 dominates outright. So
the verdict is the same one P1's G1b reached in watts: the mechanism is real and the gap is small.
**H1 stays unsupported; H4 is what changed.** Do not quote the 41% as H1 — it is the cost of the
wrong metric, not the gain from joint tuning.

### What this makes of the EMC cap — the best hardware lead left

`MAXN_gpu1300_emccap2133` is the **best state in the whole table**, and the cap is nearly
latency-free on SmolVLA: 96.2 ms capped against 98.7 ms uncapped, while cutting 0.32 J/chunk
(0.64 W mean, 27x the 0.024 W replicate floor). The aggressive cap loses: `emccap665` costs +48%
latency (146.0 ms) for less power.

**So the bandwidth knee is somewhere between 2133 and 665 MHz, and nothing in between has ever been
measured.** The AGX Orin exposes intermediate EMC steps (~1066, 1331, 1600) and all three are
untested. This also contradicts the v1 hand run on the diffusion policy (0.68 W for 36% more
latency): on SmolVLA at max GPU clock the prefix is not bandwidth-limited at 2133, so the cap is
free there and only bites below it. One afternoon's sweep, and it is the highest-value hardware item
outstanding.

---

## Addendum 3, 2026-12-01: the per-rail split, measured. Two tier-1 knobs die, one survives.

`bench/rail_split.py` on the AGX (read-only: changes no clock, no power mode, no EMC rate, needs no
sudo — `tegrastats` and the INA3221 hwmon nodes are readable by a plain user). 20 s windows,
500 ms sampling, the busy window anchored to the **tail** of the load so the model-load warmup is
excluded. Load: `smolvlm_prefix_bench.py`, 230 back-to-back rounds, fp32/512/2 cameras.

This is row 1 of the knob doc ("how many watts can any compute knob still win"), which that doc
correctly put first and which had never been run.

| rail | idle mW | sd | % of idle | busy mW | sd | delta |
|---|---|---|---|---|---|---|
| `VIN_SYS_5V0` | 4126 | 40.5 | **58.6%** | 7898 | 428.0 | +3772 |
| `VDD_GPU_SOC` | 2668 | 0.4 | 37.9% | **40900** | 5564.7 | **+38232** |
| `VDDQ_VDD2_1V8AO` | 400 | 0.0 | 5.7% | 2671 | 283.3 | +2271 |
| `VDD_CPU_CV` | 242 | 0.0 | **3.4%** | 1814 | 76.4 | +1572 |
| `AGX_MODULE` (sum of first three) | 7036 | 40.4 | — | 50612 | 6038.0 | +43576 |

### What this kills

**Every CPU knob in the doc.** `VDD_CPU_CV` is **242 mW, 3.4% of idle**, and the workload adds only
1572 mW of the 43576 mW it adds in total (**3.4%** again). CPU clock, CPU governor, cores-online and
Wan's power-gating suggestion are all competing for a rail that cannot pay: removing it entirely
would be ~3% of SoC power, and the SoC is ~28% of a successful attempt, so ~1% of `E_succ`. Below
the bar set by the exchange rate. **Do not spend the board time.**

**The "idle dominates" premise.** The doc reasons from the diffusion policy computing 50-70 ms of
every 1067 ms (~6% duty) that idle power dominates. Under SmolVLA at the operating point the duty is
96.2/500 = **19%** and busy power is **7.2x** idle, so a knob that removed the entire workload draw
would leave only **13%** of busy power standing. Idle still matters for chunk energy (37-49%
depending on the power scale) but it is no longer the dominant term, and the knob ordering that
followed from "idle dominates" does not hold for this workload.

### What survives, with its target named

**The idle-floor knobs, aimed at `VIN_SYS_5V0` and nothing else.** That rail is 4126 mW — 59% of
idle — and it is the carrier board: peripherals, USB, Ethernet, display, fan. Headless boot, stopping
unused services and unplugging peripherals act on exactly this rail, and it is the only idle term
large enough to clear the bar. It is also the only rail with any variance at idle (sd 40.5 against
0.0-0.4 for the others), i.e. the only one doing anything. Needs sudo for `systemctl`.

### A data-quality finding that bears on the E_succ frontier

`results/smolvla_feasibility.csv` carries `window_s` of **1.5-2.1 s**, and its `idle_AGX_MODULE_mW`
reads 9028-9047 mW where a 20 s window reads **7036**. A 1.5 s window at MAXN catches the devfreq
ramp (the GPU sat at 306 MHz idle and ran to 1300 MHz under load), so those power columns are not
steady-state. Taken on a sustained load with a 25 s tail, `VDD_GPU_SOC` alone reads 40.9 W where that
file's whole module reads 27.7 W.

Sensitivity check, because the frontier is built on that file (`analysis/e_succ_frontier.py` under a
rescaling of SoC energy):

| SoC energy scale | `E_succ` optimum | d | success | misranking vs watts-tuning |
|---|---|---|---|---|
| x1.0 | `MAXN_gpu1300_emccap2133` | 2 | 76% | **+41%** |
| x1.8 | `MAXN_gpu408` | 4 | 74% | **+41%** |
| x3.0 | `MAXN_gpu408` | 4 | 74% | **+42%** |

**H4's 41% is robust to a 3x error in absolute power** — it is carried by the success curve, not by
the watts. **The choice of optimal state is not**: above ~1.8x it moves from d=2 to d=4, because when
SoC energy matters more it becomes worth paying 5.8% of success to save 17% of chunk energy. So the
headline result stands and the recommended state is provisional until the power table is re-measured
per state with `bench/rail_split.py` and proper windows. That re-measurement needs sudo (to set the
states) and is now the highest-value hardware task, ahead of the EMC knee.

---

## Addendum 4, 2026-12-01: the power table was wrong, and the optimum moves. Plus the Nano.

### RETRACTION: "the GPU clock plateau is flat" does not survive steady-state measurement

`results/smolvla_feasibility.csv` was produced by `analysis/smolvla_feasibility.py` with
`--iters 15 --warmup 3`. At ~100 ms per iteration that is a **1.5 s** busy window, which is what
its `window_s` column says. Re-measured with a 25 s steady-state tail (`bench/run_rail_grid.sh`):

| state | L | busy, 15 iters | busy, 25 s | ratio |
|---|---|---|---|---|
| `MAXN_gpu1300` | 98.7 ms | 27680 mW | **50467 mW** | **1.82x** |
| `MAXN_gpu612` | 140.1 ms | 16628 mW | 21577 mW | 1.30x |
| `MAXN_gpu408` | 178.2 ms | 14319 mW | 17192 mW | 1.20x |
| `MODE_50W_gpu408` | 184.4 ms | 13932 mW | 16139 mW | 1.16x |

**The error is not uniform — it is 1.82x at the fast state and 1.16x at the slow one.** A short
window catches proportionally more of the devfreq ramp at a high clock, so the old table
*systematically understated fast states* and biased the frontier toward exactly the state it chose.

Steady-state busy power spans **16.1 to 50.5 W, a 3.1x range**. The "plateau" (306→408 MHz = 0.011 W)
is reconciled, not contradicted: it was measured as *average* power over a ~6%-duty diffusion-policy
chunk, where the board is idle almost all the time and average power is flat by construction.
**Instantaneous busy power is strongly clock-dependent; chunk-average power at low duty is not.**
Which one matters is decided by duty cycle, and SmolVLA at the operating point runs 19% duty.

### The optimum moves from d=2 to d=4

Recomputed with steady-state power and measured idle (7.04-7.26 W per state):

| state | L | d | success | busy W | E/chunk | `E_succ` |
|---|---|---|---|---|---|---|
| `MAXN_gpu1300` | 98.7 ms | 2 | 76% | 50.47 | 7.818 J | 385 J |
| `MAXN_gpu612` | 140.1 ms | 3 | 74% | 21.58 | 5.637 J | 368 J |
| `MAXN_gpu408` | 178.2 ms | 4 | 74% | 17.19 | 5.357 J | 363 J |
| **`MODE_50W_gpu408`** | **184.4 ms** | **4** | **74%** | **16.14** | **5.204 J** | **360 J** |

This is exactly what Addendum 2's sensitivity row predicted: at a ~1.8x rescale of SoC energy the
optimum moves from d=2 to d=4. The measured factor is 1.82x. **The sensitivity check earned its
keep, and Addendum 2's recommended state (`MAXN_gpu1300_emccap2133`, d=2) is withdrawn.**

**The new rule is cleaner than the old one.** The energy optimum sits exactly at the success curve's
knee: spend latency right up to d=4 (~200 ms) and not one step past it. Two independent
measurements — Mikul's n=50 accuracy curve and the steady-state power table — put the operating
point in the same place.

**H4's 41% misranking now rests on a state that has not been re-measured.** Among these four,
watts-tuning and `E_succ`-tuning agree on `MODE_50W_gpu408`. The misranking reappears only if
watts-tuning reaches further down to `MAXN_gpu306` (L=220.5 ms, d=5, success 62%), which it would,
since that is the lowest-power state in the grid. Estimated at ~509 J, i.e. **+41%** — but the
estimate scales the short-window figure by 1.15x rather than measuring it. **`MAXN_gpu306` at a 25 s
window is the single measurement that confirms or kills the project's headline result.**

### Which part of the pipeline is CPU bound: almost none of it

| | AGX |
|---|---|
| CPU rail during SmolVLA **full pipeline** (short window) | 1893 mW |
| CPU rail during **prefix only** (steady state) | 1814 mW |
| CPU rail at **idle** | 242-250 mW |
| CPU rail at **full tilt**, 11 of 12 cores spinning | **17137 mW** |

Three things follow, and the fourth rail columns corroborate the load is landing where it should
(under the CPU-only load `VIN_SYS_5V0` moved +107 mW and `VDD_GPU_SOC` +183 mW, i.e. nothing).

1. **Preprocessing is not the CPU cost.** The full pipeline draws 1893 mW where prefix-only draws
   1814 mW — image resize/normalise/pad, tokenisation and postprocessing together add about **4%**.
   This matters for an experiment already run: **reducing camera resolution cut the 4%, not the
   96%.** It could not have paid in power even if accuracy had held, and accuracy did not hold.
2. **The CPU rail is not small — the workload's use of it is.** 17.1 W of capability, of which
   inference uses 1.8 W, about **11%**. The earlier framing ("the CPU rail is 3.4%, so CPU knobs
   cannot pay") was right in its conclusion and wrong in its reason. The correct reason is that the
   CPU spends the chunk *waiting on the GPU*.
3. **C7/CC7 power gating already works, and the number proves it.** Idle is 250 mW against a 17.1 W
   capability — **1.5%**. Forcing power gating would be switching off what the kernel already
   switched off. Wan's suggestion is sound in principle and has nothing left to collect here.

**The one CPU-side knob still worth a test** is whether the GPU wait *spins*. If the inference loop
busy-waits on CUDA synchronisation rather than sleeping, the CPU burns power doing nothing for the
whole wait, and fixing it costs zero latency. That is the knob doc's "sleep vs spin" row, and it is
the only CPU row that survives. It matters most on the Nano, where the GPU wait is 448 ms per chunk.

### The Nano: the CPU share is structurally unmeasurable there

`results/rail_split_nano.csv`. The Nano's INA3221 exposes `VDD_IN` (whole module), `VDD_SOC`, and
**`VDD_CPU_GPU_CV` — one rail carrying both CPU and GPU.** No instrument on this board can separate
CPU from GPU power. That is a hard limit, not a missing measurement, and it should be stated in the
paper rather than worked around.

What can be done is bound it with a CPU-only load (no GPU, no torch):

| | idle | busy (5 of 6 cores) | delta |
|---|---|---|---|
| `VDD_IN` | 4586 mW | 9072 mW | +4486 |
| `VDD_CPU_GPU_CV` | 522 mW | 4928 mW | **+4406** |
| `VDD_SOC` | 1475 mW | 1464 mW | -11 (noise) |

A 6-core run returned +5190 mW, and 4406/5190 = 0.85 against an expected 5/6 = 0.83, so the
measurement is linear in core count and behaving. **Do not use the 6-core row:** every busy rail
reported `sd = 0.0` over n=40 there, because six spinning cores starved the sampler thread. The
5-core run shows proper variance (19.2, 6.2 mW) and is the one to quote. Per core: Nano 881 mW,
AGX 1535 mW.

**The one real board difference.** Nano CPU idle is 522 of 4586 mW = **11.4% of the module's idle
floor**, against the AGX's 250 of 7047 = **3.5%** — so idle CPU power is **3.3x more significant on
the Nano**, measured. That is the strongest case anywhere for a CPU knob, and it is still a case for
a ~1-3% effect.

**And latency is far more precious on the Nano, which cuts the other way.** It sits at d=10 on the
steep part of the success curve: d=10 is 44% and d=12 is 22%, so **100 ms costs half the successes**
there, against 5.8% near the AGX's d=2-4. Any CPU knob that slows the loop is much more dangerous on
the Nano than on the AGX, even though the rail is relatively bigger.

Not measurable today: the Nano has **no torch in any environment** (`/home/shawnkat`, with a second
user's home on the board), so SmolVLA cannot run and the inference-time CPU share cannot be bounded
even indirectly. Installing a CUDA stack on a shared teammate's board is not a call to make
unilaterally.
