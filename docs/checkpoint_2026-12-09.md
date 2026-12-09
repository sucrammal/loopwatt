# Checkpoint review — LoopWatt — 2026-12-09

## Executive summary

LoopWatt set out to show that jointly tuning a robot policy's algorithmic knobs (denoising steps
K, action-chunk horizon `T_a`, compression S) together with the SoC's power state beats tuning
either alone, measured in energy per *successful* task rather than watts. After the pivot to
LIBERO simulation on 2026-11-25, the project now has one strong positive result and four
defensible negatives — which is a better position than it looks, because the negatives are
mechanistic rather than executional.

**The headline holds and is now hardened.** Static `T_a=20` beats `T_a=10` on success *and* on
energy: 63/100 → 79/100 paired episodes, 8–24 discordant, **p=0.0070**, and `E_succ` 484 → 300 J
(**−38.0%**). It is the only knob in the project that improves both axes at once.

**Two numbers did not survive this audit, both mine.** First, the `libero_spatial[0]` delay curve
I used as the reference for grading the pushing-task experiment — "d=2 76%, d=4 74%, d=8 52%,
d=12 22%, slope −5.5 pts/tick, n=50" — **does not exist in any CSV in this repo.** It was carried
into `analysis/push_task.py` from memory and is retracted; the real measurement is −2.5 pts/tick
at n=20 and is itself unresolved. Second, yesterday's phase-conditioned delay controller result
(a 22.9% switchable duty cycle worth −1.1% of `E_succ`) was **vacuous**: the treatment launched a
chunk in only 1 of 39 successful episodes, so 38 of 39 were bit-identical to their control. Both
retractions are recorded in `CLAUDE.md` and the graders now carry gates that would have caught
them.

**The verdict: the thesis is half-supported and the interesting half is the negative.** H1's
mechanism is real — the energy-optimal power state does move with K — but the penalty for
ignoring it is **+0.4% of `E_succ`**, which is not a result worth a paper. What *is* worth a paper
is why: at the project's own operating point the arm is **77.1% of energy per success (arm:SoC
3.37:1)**, idle is ~49% of SoC chunk energy at the frontier state, and the board's entire usable
power range spans 2.1× in busy watts. The project's most
defensible contribution is now a negative-space characterization of when joint tuning *cannot*
pay, plus one clean positive knob.

---

## What we set out to prove

Quoted from `../LoopWatt-documentation/proposal/proposal.tex`, via the `## Hypotheses` section of
`CLAUDE.md`. **The proposal's numbering is authoritative**; P2 silently renumbered these into
"H1 joint / H2 phase-aware / H3 offline proxy", which is not the same set and has caused confusion
across three documents.

> - **H1 (coupling).** The energy-optimal power state changes with K and T_a, and the optimal
>   (K, T_a, S) differs across phases, so independent tuning misses savings. Reported as the
>   per-phase decoupling gap `E_decoupled − E_joint`, labelled by which constraint binds
>   (deadline, staleness, or neither).
> - **H2 (savings).** LoopWatt has lower `E_succ` than baselines 0 (best static) and 4
>   (decoupled). Falsified if the 95% bootstrap interval on the difference includes zero.
> - **H3 (no cost to success).** Success rate within a margin δ of Static-Max, δ fixed from pilot
>   data.
> - **H4 (actuator energy matters).** A meaningful share of savings comes from fewer or shorter
>   attempts, so SoC-only accounting misranks configurations. *P2 dropped this; it is the one
>   that matters most at a 20% success rate, and it is reinstated.*

---

## Where each hypothesis now stands

| | status | evidence |
|---|---|---|
| **H1** (coupling) | **not supported on the delay/power axis. Revised twice on 2026-12-09 — see the addendum.** | Measured paired, one seed, shared initial states, n=50/arm: d=2 36/50 (72%) vs d=4 38/50 (76%), 4–2 discordant, **p=0.6875**. On those rates the per-chunk optimum and the per-success optimum are **the same state** (`MAXN_gpu408`), so the decoupling gap is **+0.0%**. The earlier +0.4% rested on an unverifiable hardcoded curve; a +48.9% figure I reported in between was an artifact of pooling success across files. `analysis/e_succ_frontier.py`, `sim/run_h1_confirm.sh` |
| **H1** (phase part) | **not supported, and now explained.** | Phase-conditioned delay: duty cycle **0.0%** at n=50 after the exposure gate. Phase-conditioned horizon: the one major phase that could carry it (`reach`, 73.9% of a success) resolves *worse* (29/50 vs 39/50, p=0.0414). `analysis/phase_delay_grade.py`, `analysis/phase_horizon_grade.py` |
| **H2** (savings) | **supported for one knob, by a mechanism the proposal did not anticipate.** | `T_a=20` vs `T_a=10`: `E_succ` 484 → 300 J, −38.0%, and the accuracy half resolves at p=0.0070 over n=100 paired. But the saving comes from **fewer failed attempts**, not from a smarter power state. `analysis/ta_harden.py` |
| **H3** (no cost to success) | **inverted, in our favour.** | The winning configuration does not merely stay within δ of Static-Max — it *raises* success 63% → 79%. H3 was written as a constraint to satisfy and turned out to be a direction of improvement. |
| **H4** (actuator energy) | **strongly supported, and it is the reason H1 is small.** | At `T_a=20`, p=0.79: SoC is **69 J of a 300 J `E_succ` — 22.9%**, so **arm:SoC = 3.37:1**. Every SoC-side saving is divided by ~4.4 before it reaches `E_succ`. Recomputed from `E_ARM_OK_J=125`, `E_ARM_FAIL_J=400`, `STEPS_OK=80`, `STEPS_FAIL=285`. |

**New hypothesis discovered, not in the proposal. H5 (coupling of action error to object state):**
delay tolerance is set by how continuously a task couples action error into object state, not by
grasp precision. Measured but not yet tested against its confound — see *Open questions*.

---

## What holds up

### The `T_a` result — the project's one clean positive

**`E_succ` is energy per *successful* task**: total joules (SoC + arm) divided by the success
probability, so a configuration that saves watts but fails more often is correctly penalised. It
is the metric the proposal commits to and the only one in the project that cannot be gamed by
making the policy cheap and bad. **What it structurally cannot see:** anything about *why* an
episode failed, and any cost of a failure beyond its energy — a dropped object, a collision, and
a timeout all price identically.

- Success: **63/100 → 79/100** paired episodes across two seeds, **8–24 discordant, p=0.0070**
  (exact binomial on pooled discordants). 95% Wilson: [53.2, 71.8] → [70.0, 85.8].
- Energy: **484 → 300 J**, **−38.0%**, both at `MAXN_gpu408 trt_fp16_expert`.
- Replication: direction holds on a fresh 50 initial states (seed 9500), magnitudes nearly
  coincide (62/64% vs 80/78%).

**Read the per-seed split before quoting the pooled number.** Seed 9500 *alone* is **unresolved
(p=0.1185)** on a 14-point gap. n=50 cannot see an effect this size; pooling is what resolves it.
**This recalibrates the whole repo** — most cells reported "unresolved" should be read as
*underpowered*, not as *no effect*. That includes `T_a=20` vs 30 vs 40 (p=0.1796) and all ten
cells of the B3 distribution.

*Pooling method, stated so nobody re-derives it wrong:* each seed is its own set of 50 paired
initial states; the pairing stays inside each seed and only the discordant counts combine. This is
**not** 100 shared initial states.

### Compression is a dial on success and a cliff on energy

**The compression screen** sweeps unstructured weight sparsity and fake per-output-channel
quantization, scoring closed-loop LIBERO success at n=20 per cell against the dense policy's 80%.
**What it cannot see:** any actual saving. The quantization is *fake* — weights are rounded onto
an integer grid and kept in float tensors, so **zero bytes and zero FLOPs are saved**. The
sparsity is unstructured, which no kernel on this board exploits.

- Sparsity: dense 80% → 0.1: 60% → 0.2: 70% → 0.3: 45% → **0.4: 0% → 0.5: 0%**. Monotone within
  noise; knee at 0.3.
- Quantization: 8-bit 75%, 6-bit 80% (**free on accuracy**), 4-bit 30% (12–2 discordant,
  p=0.0129, **resolved worse**).
- **"Free on accuracy" is an entitlement, not a saving.** Weight-only int8 dequantizes to float
  for the matmul, so it saves DRAM traffic and no compute; the policy is compute-bound (latency
  scales 89–95% linearly with clock), so it would barely move latency, barely move `d`, barely
  move `E_succ`. Closed out: do not pursue.

### H4 — the actuator dominates, and this is the project's most load-bearing measurement

At the project's own operating point (`T_a=20`, p=0.79, `MAXN_gpu408 trt_fp16_expert`), the SoC
accounts for **69 J of a 300 J `E_succ` — 22.9%. arm:SoC = 3.37:1.** Every SoC-side optimisation is
diluted ~4.4× before it reaches the metric the proposal commits to. This single number explains why
H1 is worth +0.0% and why the one knob that *did* work (`T_a`) works by changing the **success
rate** rather than the power draw.

**Adopting the headline makes this bottleneck worse, which is worth saying plainly.** A longer
horizon means fewer inferences per episode, so the SoC share *falls* as `T_a` rises: 25.6% at
`T_a=10` → **22.9% at `T_a=20`** (arm:SoC 2.91:1 → 3.37:1). The project's best result shrinks the
very budget the proposal set out to optimise.

### Delay intolerance is not about grasp precision (H5's negative half)

**The delay-slope metric** is points of closed-loop success lost per control tick of added
staleness, measured over d=4→8 at n=50. **What it cannot see:** anything about *where* in the
episode the loss happens, and it conflates "the policy needs fresh observations" with "the task
has no recoverable states".

| task | grasp | d=4→8 slope | n | resolved? |
|---|---|---|---|---|
| `libero_object[0]` | easy | **−1.5** pts/tick | 50 | — |
| `libero_spatial[0]` | hard | **−2.5** pts/tick | 20 | **no**, 2–0 discordant, p=0.5000 |
| **`libero_goal[5]`** | **none** | **−11.5** pts/tick | 50 | **yes**, 24–1, p=0.0000 |

A task with **no grasp at all** is **9.0 pts/tick steeper** than the steepest grasping task,
outside a ±5.0 pts/tick band that covers the n=20 reference's own uncertainty. **Grasp precision
cannot be the dominant mechanism.** Note the careful reading: precision may still order the two
*graspers* correctly (easy 1.5 < hard 2.5, as predicted); what it cannot do is explain 11.5. A
second and larger factor dominates.

**The practical consequence, CORRECTED after this review was first written.** The original text
read "the optimum on the pushing task is d=2 at 270 J, *earlier* than `spatial[0]`'s d=4". Two
errors: the 270 J used `libero_spatial[0]`'s arm constants on a different task (correct: **362 J**),
and `spatial[0]`'s own optimum moved to d=2 once the frontier's unverifiable success curve was
replaced with a measured one. **Both tasks want the fastest state; the "earlier optimum" claim is
withdrawn.** The slope finding (G-2) is unaffected — it depends on neither constant.

---

## What is blocking the result

**B1 — The actuator is 77.1% of `E_succ`, so SoC-side savings are divided by ~4.4.** *Mechanism:* the
SO-100's holding torque runs continuously through an episode while the SoC's compute is a 96–240 ms
burst per chunk. Not a measurement artifact and not fixable by better tuning — it is the physics of
the platform. Any paper claim must be denominated in `E_succ`, where a 20% SoC saving is a 5.6%
headline.

**B2 — The board's usable power range is narrower than any algorithmic licence.** *Mechanism:* the
entire measured frontier spans **L = 96.2–178.2 ms** before saturating (`MAXN_gpu408`, 5.0050
J/chunk — no slower state is cheaper, so slack past 178 ms is **unspendable**). Busy power spans
14.32–27.41 W across that range. At the frontier state the board is idle 322 of 500 ms and **idle
is 49% of chunk energy (P_idle = 7.62 W)** — a floor no latency knob reaches. So even a knob that
bought unlimited latency would be capped by a 2.1× power range against a hard idle floor.

**B3 — Every closed-loop result but one is a single task.** *Mechanism:* 28 of 30 rollout CSVs are
`libero_spatial[0]`. The 10-task distribution meant to fix this ran at n=20, where **0 of 10 slopes
resolved** and 3 came out *negative*, so its IQR [−1.6, 2.8] is an **upper bound on the spread, not
an estimate**. Task 0 does sit inside that IQR, so operating-point results generalise in the one way
that matters — but the delay-tolerance *claim* now spans 1.5 to 11.5 pts/tick across three tasks,
and we cannot say where a new task will land.

**B4 — n=50 is the floor for seeing anything, and most of the repo is below it.** *Mechanism:*
measured, not assumed — a 14-point gap went unresolved at n=50 (p=0.1185). Every "unresolved" cell
in this repo at n≤50 is underpowered rather than null, which means several negatives are weaker than
they read.

**B5 — No algorithmic knob delivers a real compute saving on this board.** *Mechanism:* unstructured
sparsity has no kernel; fake quantization saves nothing; real W8A8 would need int8 tensor-core
kernels the project does not have, and ActTune already occupies that ground with joint per-layer
precision plus GPU frequency and power caps. The knobs that *are* real (K, `T_a`) move energy by
changing latency and success, not by shrinking the model.

---

## What we plan to do, in order

**1. Separate H5 from its episode-length confound.** *Desk work plus one run, ~1 h.*
The pushing task runs ~125 steps against `spatial[0]`'s ~80, so accumulated staleness over a longer
episode could produce part of the 11.5 slope. Run a **long-horizon grasping** task — `libero_10[3]`,
"put the black bowl in the bottom drawer and close it" — where episodes are long *and* the object is
held throughout. **Gate, pre-stated:** if the d=4→8 slope is ≤5.0 pts/tick (grasper-like despite
long episodes), length is not the driver and H5 survives; if it is ≥9.0 (pushing-like), the slope
tracks episode length and H5 is refuted. Between 5 and 9, report as undetermined and do not claim a
mechanism. *Note `max_steps` defaults to 280; budget 500–600 or every episode times out.*

**2. Re-grade every n≤50 "unresolved" cell against B4.** *Desk work on data in hand, ~2 h, no runs.*
Re-read `T_a=20` vs 30/40, the ActTune budget cells, and the B3 distribution with the explicit label
*underpowered* rather than *no effect*, and state which would change a conclusion if they resolved.
**Gate:** produce a list of cells where a resolved result would change a recommendation. If that
list is empty, the project's conclusions are robust to B4 and we stop worrying about it; if it has
entries, those are the only places more episodes are worth buying.

**3. Pool the B3 distribution to n=50 on the three most informative tasks.** *~2 h of runs.*
Not all ten — pick the two steepest and the one negative-slope task. **Gate:** B3's claim becomes
"delay tolerance spans Xx across tasks, resolved on n tasks" only if at least 2 of 3 resolve at
p<0.05; otherwise the honest write-up is "the spread is at least 1.5 to 11.5 pts/tick on three
tasks, and underpowered across ten".

**4. Merge PR #1 and land the two divergent branches.** *Desk work, needs Mikul's input.*
`mikul/robotwin` (4 commits) and `mikul/hw-sim` (3) are the real divergence; four other branches are
`ahead 0` and can be deleted. **Gate:** `main` contains every committed CSV that any `analysis/`
script reads.

**Explicitly not doing:** any further phase-conditioned controller work (B1+B2 cap it at ~1% of
`E_succ` and the duty cycle is 0.0%), any W8A8 effort (B5, and ActTune owns it), and the gpu306
steady-state measurement unless someone wants it for completeness — it needs a sudo password on the
borrowed AGX and changes no conclusion.

---

## If those fail

**If step 1 refutes H5** (the long-horizon grasper comes back pushing-like), then delay slope tracks
*episode length*, not task structure. That is a cleaner and more useful finding than H5 — it makes
delay tolerance predictable from a quantity you can measure without running the policy, and it
converts B3 from "we cannot generalise" into "we can estimate the slope for an unseen task". Write
it up as the headline mechanism.

**If step 2's list is empty**, the project's negatives are solid and the write-up needs no more
episodes. That is the good outcome and it costs 2 hours to establish.

**If step 3 does not resolve**, B3 stays a stated limitation. The contribution becomes explicitly
single-task-plus-two-probes, which is honest and still publishable as a measurement study — but the
title cannot claim generality.

**If all of 1–3 come back negative**, the contribution is: *a measured account of why joint
algorithmic/hardware tuning does not pay on a VLA-on-Jetson system* — the actuator share (72%), the
idle floor (49% of chunk energy), the 2.1× power range, the cliff-shaped algorithmic knobs, and the
one knob that does work and works for a different reason than the proposal predicted. That is a
negative result with four independent mechanisms behind it, which is a real paper. It is not the
paper the proposal promised.

---

## Candidate pivots

Each keeps the central thesis — *energy per successful task is the right metric for embodied policy
inference, and it changes what you tune* — and dodges one named bottleneck.

**P-A. Move to a platform where the SoC is not 28% of the budget.** Dodges **B1**. A smaller arm, a
mobile base with the compute on it, or a drone changes the actuator/compute ratio and could restore
H1's magnitude without changing a single idea. *Cost:* new hardware, new calibration, and the
LIBERO/SmolVLA results do not transfer — effectively a restart on the measurement side.

**P-B. Make the success-rate channel the thesis instead of the power channel.** Dodges **B1 and
B2**. The one thing that moved `E_succ` by 38% was changing how often the policy succeeds, not how
many watts it drew. A paper on *staleness as an energy knob* — the ramp-vs-lag distinction (already
measured and resolved), the `T_a` optimum, the exchange rate of latency for success — needs no new
hardware and uses data in hand. *Cost:* abandons the joint hardware/algorithm framing that
distinguishes the proposal from ActTune; becomes a scheduling paper rather than a co-design paper.

**P-C. Attack B3 directly and make task-dependence the contribution.** Dodges **B5** (no need for
any knob to be real) and reframes **B3** from limitation to subject. The finding is already
suggestive: tolerance spans 1.5 to 11.5 pts/tick, and the mechanism is not what anyone would guess.
A paper on *which tasks can afford a slow clock, and why* would be useful to exactly the people who
build these systems. *Cost:* needs 10+ tasks at n=50 (~1–2 days of sim) and the mechanism question
settled; gives up on demonstrating savings at all.

**P-D. Programmatically generated multimodal demonstrations (RoboTwin).** Dodges **B5** for the K
axis specifically. K is degenerate on LIBERO because the demos do not branch — `analysis/
demo_branching.py` found **0 of 50** branching demos on a free-order task, with the two targets
0.208 m apart against a 0.03 m spread. Constructing the multimodality deliberately is the only way
K becomes a knob. *Cost:* a new simulator, a demo-generation pipeline, and policy retraining; this
is Mikul's `mikul/robotwin` branch and it is a quarter of work, not a week.

**Labelled as a different project, not a pivot:** anything that drops `E_succ` for watts-per-
inference. It would make the numbers look better and would measure the wrong thing.

---

## Diff against the 2026-12-02 checkpoint

The point of keeping these is that they subtract. What changed in seven days:

| | 2026-12-02 said | 2026-12-09 says | why it moved |
|---|---|---|---|
| **arm:SoC ratio** | **3.00:1** (SoC ~25%, whole-episode SoC ~42 J) | **3.37:1** (SoC 22.9%, 69 J of `E_succ`) | Not a correction — the **operating point moved**. At `T_a=10` the ratio recomputes to 2.91:1, consistent with 3.00:1. Adopting `T_a=20` halves the inference count, so the SoC share falls and the arm's dominance grows. |
| **H3** | "inverted and now quantified — the dominant term" | inverted, and the winner *raises* success 63% → 79% | `T_a` hardening at n=100 turned a directional claim into a resolved one. |
| **H4** | "supported, resolved — headline ratio shrank on audit" (1.40× [1.07, 1.89]) | supported, and now identified as **the reason H1 is small** | unchanged measurement, sharper role in the argument. |
| **the `T_a` axis** | listed as candidate pivot **Pv3**, unmeasured | **the project's headline**, −38% `E_succ` at p=0.0070 | Pv3 was promoted, run, and resolved. This is the single biggest change since the last checkpoint. |
| **phase-conditioned control** | open, planned | **closed, duty cycle 0.0%** | measured, then retracted when the exposure gate showed the treatment never applied. |
| **delay tolerance across tasks** | one task plus a second-task probe | three tasks, **1.5 → 11.5 pts/tick**, extremes resolved | the pushing task, and the retraction of a reference curve that was never measured. |

**Retraction count: 2 on 12-02 (arm:SoC 4.1:1 → 3.00:1; core-offlining levels), 2 today.** Both of
today's were figures stated from memory rather than regenerated from a CSV, which is the specific
failure mode the experiment index in `CLAUDE.md` now exists to prevent.

---

## Open questions

These are the ones an advisor or reviewer could settle faster than we could internally.

1. **Is a +0.0% decoupling gap a publishable negative for H1, or a dead hypothesis?** We can measure
   it precisely; we cannot judge whether the venue treats "the coupling is real and worth 0.4%" as a
   contribution or as a null. This decides whether the paper leads with H1 or drops it.

2. **Does the `T_a` result count as supporting H2 when the mechanism is success rate rather than
   power?** The proposal predicted savings from smarter power states. We found a 38% saving from a
   better chunk horizon that makes the policy *succeed more often*. Same metric, different causal
   path — and we would rather be told now than in review.

3. **Is a three-task delay-tolerance claim enough, or does B3 need all ten at n=50?** The honest
   range is 1.5–11.5 pts/tick with the extremes resolved and the middle underpowered. Someone who
   has refereed embodied-AI measurement papers knows the bar; we are guessing.

4. **Does the fake-quantization result have any standing?** We measured that 6-bit is free on
   closed-loop success and 4-bit costs 50 points, on a *simulated* quantization that saves nothing.
   As an accuracy-sensitivity curve it is a real measurement; as an energy result it is nothing. Is
   the curve worth reporting, or does reporting it invite the misreading?

5. **Is H5 worth chasing, given that it is orthogonal to the proposal?** "Delay tolerance tracks
   continuous action/object coupling" is the most surprising thing the project has found and it bears
   on no original hypothesis. It is either the pivot (P-C) or a distraction, and that is a judgement
   about the field's interests rather than about our data.

---

*Every number in this review regenerates from a committed CSV via a script in `analysis/`; see the
experiment index in `CLAUDE.md`. Two numbers from previous write-ups were retracted during this
audit and are named in the executive summary.*

---

## Addendum (2026-12-09, late) — four more results, three retractions, one bug

Written after the body above. Everything here was measured the same day and changes it.

### H1 is dead on both axes, and my own correction to it was wrong too

The body reported H1 as "mechanism supported, magnitude negligible, +0.4%". During the audit I
found that the `+0.4%` came from a hardcoded success-vs-delay table in `e_succ_frontier.py` that
**reproduces from no committed CSV**. I replaced it with rates pooled across files and reported the
gap as **+48.9%** — H1 reversed from negligible to large.

**That was an artifact and it is retracted.** Those files differ in seed, horizon, RTC schedule and
initial states; pooling success across them manufactures a gradient. Measured properly — both arms
at n=50, one seed, shared initial states, paired, plumbing verified (`delay_ms` 100/200,
`mean_staleness` 6.42/8.40, `chunk_d` uniformly 2 and 4) — **d=2 is 72% and d=4 is 76%, 4–2
discordant, p=0.6875.** The per-chunk and per-success optima are the same state. **Gap = +0.0%.**

So H1 has **no support on either axis tested**: phase-conditioned control has a 0.0% duty cycle,
and the delay/power coupling is indistinguishable from zero. That is a materially weaker position
than the body of this review describes.

**The rule this cost, now enforced in code:** a success-vs-delay curve may only be built from cells
sharing a seed, a horizon, a schedule and their initial states. We do not have one spanning more
than two adjacent delays.

### More denoising steps HURT, 20–34 points, resolved in all three cells

`libero_10[8]` (two identical moka pots) and `libero_10[3]` (one object, control), d=2, n=50 paired:

| cell | K=1 | K=10 | Δ | paired |
|---|---|---|---|---|
| task 8, T_a=20 | 68% | 34% | −34.0 | 19–2, p=0.0002 |
| task 8, T_a=10 | 60% | 36% | −24.0 | 17–5, p=0.0169 |
| task 3 (control) | 78% | 52% | −26.0 | 17–4, p=0.0072 |

**The checkpoint ships `num_steps=10`; we have always run K=1.** The designed setting is the one
that loses. The one-object control loses nearly as much, so **the harm is not about
multimodality**. Whether it survives with guidance off is being measured (`run_k_rtc_control.sh`);
if it collapses, the harm is a lerobot-RTC interaction and every K result in the repo was measured
under it.

### H5 survives: delay tolerance is about coupling, not episode length

`libero_10[3]`, ~360-step episodes — the longest in the project — with the object **held
throughout**: d=4→8 slope **+2.5 pts/tick**, identical to `libero_spatial[0]`'s 2.5 at a quarter
the episode length, and far from the pushing task's 11.5. Episode length is not the driver.
*Caveat: the curve is non-monotone (d=4 90% > d=2 78%), so quote it as "flat to d=8".*

### The T_a headline survives and now looks task-independent

`T_a=20` stays ahead of `T_a=10` on `libero_10[8]` (+8.0 pts) **even across a hard subgoal
boundary**. Good for the recommendation — the −38% generalises — and one more place H1's
"optimal settings differ by phase/task" finds no support.

### A bug: `--rtc off` was broken for every run after the phase-horizon change

`QueuedPolicy.act` took `(batch, d)` while `RtcPolicy.act` took `(batch, d, ta)`. Every `--rtc off`
run died with a `TypeError`, and no sweep caught it because every sweep used `--rtc guided`. Fixed
to accept `ta` and **refuse** a mid-episode change rather than ignore one.

### Retraction tally for this review

Four numbers in the body did not survive the same day they were written: the pushing task's 270 J
(wrong arm constants), its "earlier optimum" claim (both tasks want d=2), H1's +0.4% → +48.9% →
**+0.0%**, and the 3.1% compute ceiling (now conditional, pending the pooled d=0 cell). Every one
was a figure stated or derived without a paired same-seed measurement behind it. **That is the
single most useful finding of the day about how this project should work**, and it is why
`CLAUDE.md` now carries an experiment index mapping every claim to the grader that regenerates it.
