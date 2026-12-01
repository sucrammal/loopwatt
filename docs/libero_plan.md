# Moving the experiment to LIBERO

Status: design sketch, 2026-11-25. Nothing here is measured yet.

## Why

P2 stalled for two reasons that are both about *measurement*, not about the method:

- The policy reached 4/20 on the real peg insertion, so every success-rate comparison ran at an
  n where nothing separates from anything (Wilson [8.1%, 41.6%]).
- The offline proxies `e_gt` and `e_joint` were flat in K, so the quality half of the join could
  not price the knob the controller turns. A controller cannot trade accuracy for watts when the
  accuracy model says the knob is free.

Simulation fixes both, and fixes a third thing we never had: **success is a ground-truth predicate
on sim state**, so it is exact and free, and so are phase boundaries. G3's missing phase detector
becomes a predicate over gripper-object distance, contact flags, object height and alignment error
rather than a classifier we have to train and trust.

## What a sim run has to produce

The two-stage structure does not change. `analysis/join_table.py` joins a hardware grid against a
quality profile; sim replaces only the quality side.

| stage | before | after |
|---|---|---|
| hardware | `L(K, S)`, `P(K, T_a, S)` from `bench/chunk_bench.py` on the Jetson | unchanged |
| quality | `e_joint(phase, K, d, T_a)`, teacher-forced, offline | **online success rate** from closed-loop rollouts |

That swap is the whole pivot. Everything below is about producing the right-hand column.

## Knobs

The policy is `HuggingFaceVLA/smolvla_libero` (SmolVLA fine-tuned on LIBERO, base
`lerobot/smolvla_base`, apache-2.0).

| knob | config field | range | free at inference? |
|---|---|---|---|
| **K** | `num_steps` | 1..10+ | yes — flow-matching integration steps, the direct analog of DDIM steps |
| **T_a** | `n_action_steps` | 1..50 | yes — `chunk_size` is 50 |
| prefix reuse | via `use_cache` | every chunk .. every N | yes, needs implementing |
| VLM depth | `num_vlm_layers` | 0..16 | **no** — dropping trained layers needs a retrain |

### Why this architecture might couple where the UNet did not

The decoupling gap on real hardware was 1.0% (AGX) / 2.6% (Nano): the argmin clock moved across the
grid, but never far enough to pay. The likely reason is that a diffusion UNet is homogeneous — K
scales one kind of work, so the compute/memory balance is nearly constant in K and the optimal DVFS
point barely moves.

SmolVLA is not homogeneous. It is a 500M VLM prefix (run once per chunk, memory-bandwidth-bound)
plus a small action expert (run `num_steps` times, compute-bound). K scales **only** the
compute-bound half. Memory-bound and compute-bound work have different optimal clock/EMC points, so
sweeping K should move the argmin further than it did on the UNet.

Prefix-cache reuse is the complementary knob: it scales only the memory-bound half. K and
prefix-reuse pull on opposite resources, which makes that pair the best candidate for the coupling
H1 needs.

**This is a hypothesis about mechanism, not a result.** Written as a story it cannot be wrong, so
it gets a gate with predictions that can fail:

> **G8 (heterogeneous coupling).** Run `bench/chunk_bench.py` with SmolVLA on the AGX over
> {K} x {prefix reuse rate r} x {power state S}. Predictions, all falsifiable:
>
> 1. **The argmin GPU clock rises with K.** More compute-bound work should pull the optimum toward
>    higher clocks. If the argmin clock is flat in K, the compute/memory split is not doing what
>    this story says.
> 2. **The argmin GPU clock falls, or the argmin EMC clock rises, as prefix reuse drops** (more VLM
>    work = more memory traffic). Opposite direction to (1). If both knobs move the optimum the
>    *same* way, they are not pulling on different resources and the pair is no better than K alone.
> 3. **`E_decoupled - E_joint` over the (K, r) grid exceeds 2.6%**, the larger of the two gaps we
>    measured on the UNet. The whole point is to beat the knob pair we already have; matching it is
>    a negative result.
>
> Fails if the gap stays inside the measurement floor. The AGX's median within-cell sd is 0.024 W,
> so the gap needs replicates to be distinguishable at all -- the Nano's argmin margins of
> 0.001-0.132 W at n=1 are exactly the trap to avoid repeating.

Note what G8 does **not** need: it does not need the policy to be good, or the task to be solved.
It is a pure hardware measurement, so it can run on the Jetson in parallel with the sim work and
does not wait on G7.

### The deadline has to be made to bind

LIBERO runs at 20 Hz, so `dt = 50 ms` and the chunk deadline is `T_a x 50 ms`. At the checkpoint's
`chunk_size` of 50 that is **2500 ms** — no configuration we can run will miss it, the deadline
constraint disappears, and we reproduce P2's flat result in a new environment.

T_a must be driven into the binding regime: T_a=4 is a 200 ms budget, T_a=2 is 100 ms. Choose the
T_a grid from the measured `L(K)`, not in advance.

With `n_obs_steps = 1` there is no observation history, so the staleness constraint
`T_a + d <= horizon - (n_obs_steps - 1)` simplifies to `T_a + d <= 50`.

## Knob backlog, ranked (2026-11-25)

K is degenerate for this policy (see the finding below). Replacing it is now the critical path,
so the candidates are tracked here with the reasoning rather than as a loose list.

### What K's failure teaches about choosing the next one

Two requirements, both of which K violates:

1. **A knob must scale the DOMINANT cost.** Measured: `L(K) = 288.4 + 37.07*K` ms, R^2 = 0.99.
   At K=1 the fixed VLM prefix is **89%** of latency; K only scales the 37 ms/step action expert.
   Even at its best K moves about half of total latency, and it is the minority term.
2. **A knob must trade against something the policy needs.** K buys sampling fidelity, and for
   behaviour cloning on near-unimodal demonstrations fidelity means variance, not accuracy.

So the target is **the 288 ms prefix**, and nothing tried so far touches it.

### Tier 1 -- free, available now, attacks the dominant cost

| knob | why it should work | cost to try |
|---|---|---|
| **T_a / replan rate** | A genuine two-sided trade: small T_a = fresh observations but inference every few steps (high energy rate, tight deadline); large T_a = fewer inferences but staler actions. And T_a *sets* the deadline budget (`T_a x 50 ms`), so it couples to the power state by construction, which is what H1 needs. Published evals show it flat in success **only because none of them inject delay**. | none, already wired |
| **Image resolution** | SmolVLM2's prefix is dominated by vision tokens, which scale with resolution. This is the only knob tried so far that moves the 288 ms term. Lower resolution degrades accuracy monotonically -- the correct direction, unlike K. | a resize |

### Tier 2 -- small code work, highest payoff for the thesis

| knob | why it should work | cost to try |
|---|---|---|
| **Camera subset, per phase** | Dropping one of two cameras roughly halves the vision tokens. It is **inherently phase-dependent**: the wrist view decides grasp and insert, the agentview decides reach and transport. A controller that drops the irrelevant camera per phase *is* the project's thesis, rather than a knob we hope turns out to be phase-dependent. | obs plumbing + a retrain check |
| **Prefix-cache reuse rate** | Re-run the VLM every N chunks instead of every chunk, reusing the cached KV. This is G8's complementary knob: it scales the **memory-bound** half while K scales the compute-bound half, so the pair should have different optimal DVFS points. `use_cache` is already true. | expose reuse across chunks |

### Tier 3 -- if Tier 1 and 2 do not yield

| knob | note |
|---|---|
| **Temporal ensembling (ACT-style)** | Run inference *more often* and average overlapping chunk predictions. The rare knob where more compute genuinely buys accuracy; the direct inverse of T_a. |
| **Model swap / distillation** | Discrete, large latency steps, needs training. |
| **Best-of-n with a selector** | Trades compute for accuracy in the right direction, but needs a selector that is itself trustworthy. |

### Order of work

1. **T_a x staleness grid.** Free, and the deadline model already assumes this knob. The staleness
   half is the missing piece and nobody has measured it.
2. **Resolution.** The only lever on the 288 ms prefix.
3. **Cameras per phase.** The one that belongs in the paper, because it is phase-dependent by
   nature rather than by hope.

### Keep in mind

K's failure is a **result**, not only a setback: *for flow-matching VLAs the denoising-step knob is
degenerate -- more compute buys variance, not accuracy* -- with a measured mechanism (3.67x sample
sd, 4.2x on the gripper channel, 2.26x jerk) and a falsified premise behind it. It motivates why
knob *selection* is part of the method, which strengthens the contribution rather than weakening
it.

## The gate before any controller work

P2 died because the policy was invariant to the knob the controller turns. The sim version of that
failure is a ceiling effect: an easy task where every K succeeds.

> **G7 (knob slope).** Sweep K in {1, 2, 4, 8, 10} at fixed T_a, >= 50 episodes each, on a stock
> LIBERO task. Pass if online success has a monotone slope in K with non-overlapping 95% Wilson
> intervals between the endpoints.

If G7 fails the task is too easy or too hard and we change the task, not the controller. This is a
day of compute and it is the precondition for everything downstream. Nothing in the two-stage join
is worth building until it passes.

## Finding: K is not an accuracy knob for this policy (2026-11-25)

Measured on the fixed harness, `libero_spatial[0]`, T_a=10, n=10 per K, paired on init states:

| K | success | 95% Wilson | L_med (ms) | slack vs 500 ms | E_act/success (J) |
|---|---|---|---|---|---|
| 1 | 9/10 | [59.6%, 98.2%] | 304.6 | +195 | 172 |
| 2 | 7/10 | [39.7%, 89.2%] | 341.4 | +159 | 302 |
| 4 | 6/10 | [31.3%, 83.2%] | 435.1 | +65 | 405 |
| 8 | 6/10 | [31.3%, 83.2%] | 569.0 | **-69** | 412 |
| 10 | 7/10 | [39.7%, 89.2%] | 641.1 | **-141** | 305 |

G7 **fails on interval width, not direction**: 9/7/6/6/7 tracks the published ablation
(80.5 / 74.0 / 66.0 / 65.5 at n=200) but n=10 cannot resolve it. Separating 90% from 60% needs
n ~ 32 per K unpaired, n ~ 24 paired; the published 80.5-vs-65.5 needs n ~ 137. The real G7 is
10 tasks x 50 init states = 500 episodes per K, which is what the cluster is for.

### Why success falls with K -- mechanism, measured

Two hypotheses, tested without rollouts by sampling the chunk repeatedly from one frozen
observation (`sim/k_variance.py`, 8 samples per K):

| K | across-sample sd | pos | rot | gripper | within-chunk jerk |
|---|---|---|---|---|---|
| 1 | 0.0276 | 0.0365 | 0.0061 | 0.0654 | 0.0414 |
| 4 | 0.0880 | 0.1248 | 0.0227 | 0.1737 | 0.0833 |
| 10 | 0.1014 | 0.1191 | 0.0264 | 0.2732 | 0.0939 |

Both supported. Across-sample sd rises **3.67x**, within-chunk jerk **2.26x**.

- **H-B (fidelity).** At K=1 a single full-length Euler step from noise lands near the conditional
  *mean* of the action distribution. Larger K integrates the flow properly and lands on a genuine
  *sample*. For behaviour cloning on near-unimodal demonstrations the mean is the right action and
  a sample is the mean plus noise, which compounds in closed loop.
- **H-E (smoothness).** The 50 chunk actions are generated jointly, so more steps means more
  variation along the chunk and a jerkier trajectory, which tracks worse under OSC.

The sharpest signal is the **gripper channel, up 4.2x** -- the largest of any, and the only
effectively binary one. Variance there means samples disagree about *when to close the gripper*,
which for pick-and-place decides the task. It also matches the observed bimodality: episodes
either finish in ~78 steps or never finish at all.

### What this does to the premise

LoopWatt needs K to trade accuracy against energy so a controller can spend compute where the
task is critical. For a flow-matching VLA it does the opposite: **K=1 is cheapest in compute,
highest in success, and lowest in energy per success.** Three axes, one winner, no trade. A
controller has nothing to do with K here.

Two consequences, and the second is the live one:

1. **K is the wrong algorithmic knob for this policy family.** Candidates that genuinely buy
   accuracy with compute: best-of-n sampling with a selector, test-time ensembling over chunks,
   resolution, or returning to a diffusion policy where low K is visibly degraded.
2. **Staleness is untested by anyone and is the path the project actually depends on.** Every
   published eval runs synchronously: observe, infer, act. None injects latency. The real chain is
   **K -> L -> d = ceil(L/dt) -> acting on stale observations -> success**, and at T_a=10 the K=8
   and K=10 cells are already infeasible (-69 and -141 ms of slack). Those configurations have
   never been evaluated under the delay they actually impose. `--stall-hold` exists for this.

### H4 confirmed as a side effect

Per-episode actuator energy is flat in K (121-128 J, no trend), but **energy per success swings
2.4x** (172 -> 412 J) purely through the denominator: a failed attempt burns a full episode of
actuator energy and returns nothing. That is H4 nearly verbatim, and it is the hypothesis P2
dropped as untestable. Absolute joules still carry the uncalibrated `P_quiescent`, but the ratio
across K does not -- it is driven by success rate, not by the power model.

## Knob screen: the prefix is 91% of latency, and there are exactly two routes out (2026-11-29)

`sim/knob_screen.py` measures a candidate knob's latency and its divergence from the checkpoint's
own configuration on one frozen mid-task observation, with no rollouts. It exists because the
staleness sweep appeared to collapse the decision: success is 7/10 at d=0, 4/10 at d=2
and 0/10 at every d >= 5, while measured latency is 311 ms, i.e. d=7 -- so the policy
looked dead at its own operating point, and the only question worth asking of a knob
was whether it moved L enough to put d back under the cliff.

**That premise was wrong** (2026-11-30): the curve was measured on a naive async time
base, and aligned it is flat to d=10. The screen's *latency* numbers stand and its
decomposition is what identified the vision encoder as the real cost, but the d<=2
target it was built around is not the right target. See the 2026-11-30 section.

`L = prefix + per_step * K` is solved per cell from two measured points (K=1, K=5). Cells are
visited **round-robin** for several passes and each latency is the median across passes. That is
not fussiness: the first version measured each cell to completion in turn and the table was
worthless -- over fifteen cells the reference drifted from 304 ms to 610 ms and the fitted
per-step cost came out non-monotonic in resolution, because sustained MPS load throttles and
elapsed time inside the run aliased onto the knob.

Measured, `libero_spatial[0]`, K=1, T_a=10, 5 interleaved passes (MPS, this Mac):

| res | cameras | L (ms) | IQR | prefix (ms) | per step (ms) | d | dev / floor |
|---|---|---|---|---|---|---|---|
| 512 | both | 311.3 | 4.9 | 282.1 | 29.22 | 7 | — (reference) |
| 256 | both | 141.3 | 6.0 | 112.5 | 28.73 | 3 | 9.1 |
| 128 | both | 103.6 | 1.7 | 75.7 | 27.91 | 3 | 9.7 |
| 512 | agentview | 192.6 | 2.6 | 163.6 | 29.01 | 4 | 9.9 |
| 256 | agentview | 114.5 | 1.8 | 86.7 | 27.77 | 3 | 10.6 |
| **128** | **agentview** | **90.1** | 2.5 | 62.0 | 28.02 | **2** | 11.0 |
| 512 | wrist | 187.6 | 1.2 | 157.0 | 30.55 | 4 | 8.6 |
| 256 | wrist | 107.9 | 1.4 | 78.2 | 29.77 | 3 | 10.5 |
| **128** | **wrist** | **83.5** | 2.5 | 54.0 | 29.55 | **2** | 9.8 |

Four readings, in order of how load-bearing they are:

1. **`per_step` is constant at 27.8-30.6 ms across every cell.** The action expert does not care
   about resolution or camera count, so the decomposition is clean and the whole knob effect lands
   on `prefix`. That also re-confirms K's problem from a new direction: K scales the one term that
   no other knob touches, and it is the smaller one.
2. **Resolution is the strongest single lever on the prefix**: 282 -> 112 -> 76 ms at 512 -> 256 ->
   128 with both cameras. Vision tokens scale with resolution, as predicted, and 256 px already
   buys a 2.5x cut.
3. **Dropping one camera cuts the prefix by ~43%** (282 -> 157/164), close to the halving that a
   token count predicts. It composes with resolution: 128 px with one camera runs at 54-62 ms of
   prefix, 83-90 ms total, which is **d=2** -- the largest delay that has ever scored above zero
   on this task.
4. **Every off-nominal cell diverges 8.6-11.0x the sampling noise floor.** The `dev` column is a
   one-directional tripwire (see the script's docstring): a large value means the knob changed what
   the policy does and says nothing about which way. All nine cells trip it, which is what a
   fine-tuned checkpoint fed an input format it never saw should do. So the latency win cannot be
   banked without rollouts, and the rollout that matters is the **control at d=0**: if 128 px fails
   there too, the resolution is simply out of distribution and its latency is worthless.

### Two routes, and they are alternatives

The screen splits the remaining knob space cleanly in two. Everything in the ranked backlog is one
or the other, and the controller design depends on which one survives.

- **Route A -- cut L so d falls under the cliff.** Resolution and camera subset. Measured, free,
  available now, and it reaches d=2. Its risk is accuracy: the knob is out of distribution by
  construction, and the tripwire fired on every cell.
- **Route B -- tolerate d instead of cutting it.** Real-time chunking (`--rtc guided`, now
  implemented in `sim/libero_rollout.py:RtcPolicy`) treats each chunk as an inpainting problem:
  the d actions already committed while inference runs are held fixed and the rest is guided
  toward continuity with them. It needs no retrained checkpoint, costs ~6 ms at K=1, and is
  measured at d=7 where plain chunking scores 0/10, so **any** success is a win.

Route B is the more valuable of the two if it works, for a reason that has nothing to do with its
success rate. RTC's guidance acts *during* flow integration, so it can only use the steps K gives
it. If success under RTC rises with K while plain chunking's falls, then **K stops being
degenerate the moment delay is real** -- more compute buys delay tolerance rather than sampling
variance -- and the knob the whole project was built around comes back with a measured mechanism
instead of being replaced. That is the single most valuable outcome available from this sweep, and
it is falsifiable in the same ten episodes.

### Prefix-cache reuse is dead, and the staleness sweep already killed it

Reuse was Tier 2 in the backlog. It does not need implementing, because `embed_prefix` takes
`state` as well as the images: the prefix holds the *entire* conditioning, and the suffix is only
the noised actions and the timestep. Reusing a prefix for r chunks therefore means generating r
chunks from one observation, which is open-loop execution dressed as a compute knob. In the units
the staleness sweep already measured, one reuse at T_a=10 adds **10 steps of staleness**, landing
at d >= 12 where every cell scored 0/10. It cannot be a win here.

What survives from the idea is narrower and is Tier 3: reuse the *image* KV while re-embedding
state, so vision is stale but proprioception is fresh. That is real surgery on `embed_prefix`, and
it is only worth doing if Route A shows the vision half is what the prefix is spending on -- which
the table above says it is.

## Finding: the async baseline was mis-specified, and the constraint is staleness (2026-11-30)

**This section supersedes the two below it.** Both of those rest on the staleness curve in
`results/staleness.csv`, and that curve measured an async model that no hardware implements.

### The time base has to be aligned

A chunk computed from `obs(s)` becomes available `d` steps later, at `s+d`. So the action to
execute at step `s+d` is chunk index **d**. Executing index 0 replays an action intended for `d`
steps ago.

`QueuedPolicy` does the latter: it hands the policy a `d`-step-old observation and lets the
policy's own queue run from index 0, which shifts the chunk's whole time base by `d`. That is what
`results/staleness.csv` measured. `RtcPolicy` executes indices `d .. d+T_a-1`, which is what a real
asynchronous engine does. Same policy, same delays, same seeds, same init states:

| d | 0 | 2 | 5 | 7 | 10 | 14 | 20 |
|---|---|---|---|---|---|---|---|
| naive time base (`QueuedPolicy`) | 7/10 | 4/10 | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| **aligned time base (`RtcPolicy`)** | 7/10 | **7/10** | **6/10** | **7/10** | **6/10** | 0/10 | 0/10 |
| E_act / success, aligned (J) | 291 | 295 | 415 | 317 | 451 | inf | inf |

The aligned curve is **flat at 6-7/10 to d=10**, which is 500 ms at 20 Hz, and then collapses.
The usable delay budget is **5x** what the naive model reported. Measured latency at K=1 is 311 ms,
i.e. d=7, so the real operating point sits comfortably inside the flat region rather than past a
cliff -- the opposite of what was reported on 2026-11-29.

These cells use `--rtc-schedule ZEROS`, and at K=1 that is **mathematically identical to plain
sampling on the executed window**, which is why the result is attributable to indexing and not to
RTC. ZEROS sets `weights[:min(d, horizon)] = 1` and zero elsewhere, so the executed window gets
weight zero; the correction is `grad(x1_t, x_t, grad_outputs=err)` and since
`x_t.requires_grad_(True)` is set only *after* `v_t` is computed, `dx1_t/dx_t` is the identity and
the correction equals `err` elementwise -- zero wherever the weights are. At K=1 there is a single
Euler step, so the network never sees a modified `x_t` either. **Not yet verified numerically**: a
direct action-level equality check between `ZEROS` at K=1 and plain sampling at offset `d` is still
owed, and until it is run this argument is read off the source rather than measured.

### It is staleness, not the deadline

In the aligned curve `d` and `d - T_a` cross zero together at T_a=10, so the collapse at d=14 is
consistent with either the chunk deadline (`d <= T_a`, the arm stalls otherwise) or staleness
itself. `sim/run_knob_sweep4.sh` separates them, and the test that runs the comparison backwards is
decisive:

| cell | stalls | success | predicted by deadline | predicted by staleness |
|---|---|---|---|---|
| d=5, T_a=4 | 1/chunk, 70 total | **7/10** | fail | pass |
| d=2, T_a=4 | 0 | 5/10 | pass | pass |
| d=14, T_a=20 | **none** | **0/10** | pass | fail |
| d=20, T_a=20 | **none** | **0/10** | pass | fail |

**Staleness wins on both tests.** `d=5, T_a=4` stalls every single chunk and is the best cell in the
sweep; `d=14, T_a=20` never stalls, runs a normal 280-step episode, and scores zero. So:

- **Stalling is nearly free.** Holding the last pose for a few steps per chunk costs some actuator
  energy and little success. The `max(0, d - T_a)` stall term is not where the damage is.
- **The chunk deadline `L <= T_a * dt` does not bind in sim.** This is a real divergence from the
  hardware grid, where `L > T_a * 33.3 ms` predicted stalls on 96/96 Orin Nano cells with zero
  disagreements. Those are not contradictory -- the grid predicted *stalls*, which do occur; what
  sim adds is that stalls then cost almost nothing. H1's mechanism survives; its consequence does
  not.
- **The binding constraint is `d <= ~10`, i.e. `L <= ~500 ms`**, and it is a property of how far
  ahead the policy can usefully predict, not of the control-loop schedule.

### What this does to the knob search

The target changes from "cut L" to "tolerate d", and the two are not the same knob family. Cutting
L is closed anyway: resolution, camera subset and VLM depth each score 0/10 at d=0 (see below), so
there is no latency to buy on this checkpoint. Tolerating d is wide open and almost untested.

It also meant our one test of RTC's *guidance* had been run in the only regime where it could not
help. Every LINEAR/EXP cell sat at d=7, where aligned chunking already scores 7/10 -- nothing left
to fix, so guidance could only do harm, and did (ZEROS 7/10, LINEAR/10 2/10, LINEAR/30 0/10).
`sim/run_knob_sweep5.sh` therefore retested it at d >= 14, where ZEROS scores 0/10 and there is
something to rescue.

### RTC's guidance does not rescue it either (`results/delay_tolerance.csv`)

All at T_a=20, so `d <= T_a` and no stalls confound anything:

| schedule | weight | K | d | success |
|---|---|---|---|---|
| LINEAR | 10 | 5 | 14 | 0/10 |
| LINEAR | 10 | 1 | 14 | 0/10 |
| EXP | 10 | 5 | 14 | 0/10 |
| LINEAR | 3 | 5 | 14 | 0/10 |
| LINEAR | 10 | 5 | 20 | 0/10 |

Five cells, every one zero, against the ZEROS control's 0/10 at the same d. Neither schedule,
neither weight, neither K. So the complete RTC result on this task is: **the chunk re-indexing is
worth everything and the guidance is worth nothing or less.** That is a negative result about
guidance specifically, not about RTC's premise -- the inpainting view of asynchronous chunking is
exactly what motivated the re-indexing that *did* work.

It also closes the only free knob in the delay-tolerance family. Everything remaining is new code
or a retrain.

Candidate delay-tolerance knobs, in order of what they cost us:

| knob | cost | note |
|---|---|---|
| RTC guidance at d >= 14 | free, **tested: no effect** | 5 cells x 10, all 0/10 across LINEAR/EXP, weight 3/10, K=1/5, d=14/20 |
| Action blending at the switch point | small | smooth the old chunk into the new one instead of hard-pinning |
| Training-time RTC (arXiv 2512.05964) | retrain | authors report it beating inference-time RTC specifically at **higher** delay |
| Delay-conditioned policy (`d` as an input) | retrain | the principled version; the policy learns to predict `d` steps ahead |
| `n_obs_steps > 1` | retrain | history lets the policy extrapolate its own lag; SmolVLA ships with 1 |

## Steps 1 and 2 of the checkpoint plan, measured (2026-11-30, later)

### B4a: the ZEROS-equals-plain-sampling claim is exact

`sim/verify_zeros.py`, 20 frozen observations along a real trajectory, d=7, T_a=10, identical noise
passed to both calls via `predict_action_chunk(noise=...)`:

| K | executed window, max abs diff | pinned window, max abs diff | verdict |
|---|---|---|---|
| 1 | **0.000e+00** | 3.595e+01 | identical, guidance live |
| 5 | 3.718e+00 | 4.270e+00 | diverges, as predicted |

The executed window is **bit-identical**, not merely within tolerance, while the pinned prefix moved
by up to 36 — so the guidance machinery was unquestionably running and is provably absent from the
indices we execute. The test is two-sided by construction for exactly this reason: a one-sided
version would also have passed if `prev_chunk_left_over` had short-circuited the guidance entirely.
K=5 diverging confirms the "K=1 only" half of the argument, since with more than one Euler step the
network sees the modified `x_t`.

**So the d=7 recovery is attributable to chunk re-indexing and not to RTC**, and the ~500 ms budget
rests on a proof rather than on a reading of the source. Gate passed.

### B4b: the initial-hold confound does not change the curve

`RtcPolicy` was executing chunk index `d` from step 1, which skips the first `d` steps of planned
motion -- a head start worth ~9% of a successful episode, in the aligned model's own favour. It now
holds the arm with the reference no-op `[0,...,0,-1]` for `d` steps first, which is what a real arm
does at startup, counted as stall steps rather than policy steps. Verified applied: warmup steps per
episode are exactly d (2, 5, 7, 10).

| d | no hold | with hold | delta |
|---|---|---|---|
| 2 | 7/10 | 9/10 | **+2** |
| 5 | 6/10 | 5/10 | -1 |
| 7 | 7/10 | 6/10 | -1 |
| 10 | 6/10 | 7/10 | +1 |

The pre-stated gate was "within ±1 success per cell", and **d=2 missed it by one success** -- in the
direction that strengthens the finding, not weakens it. At n=10 and p≈0.7 the binomial sd is ~1.45
successes, so a ±2 swing is inside one sampling sd and the gate was tighter than the measurement's
own resolution. Recording it as a miss rather than quietly widening the gate: the shape is
unchanged (flat 5-9/10 through d=10, zero at d=14), and the head start was not what produced it.

### Step 2: SmolVLA's prefix on the AGX is 185.7 ms, and d lands inside the flat region

Running the real policy on either Jetson is blocked and will stay blocked without a port: NVIDIA's
CUDA torch wheels for JetPack 6 are **Python 3.10 only**, LeRobot requires 3.12,
`jetson/lerobot_py310.patch` deliberately excludes SmolVLA ("the other policies pull in code that
needs newer torch"), and no cp312 CUDA wheel exists for JP6.2 either -- the jetson-ai-lab index is
cp310. The AGX is on torch 2.4.0 (JP6.0) and the Nano on CUDA 12.6 (JP6.2) with Python 3.10 only.

So `bench/smolvlm_prefix_bench.py` measures the dominant term directly, under plain `transformers`,
with no lerobot in the way. Measured on the AGX at **pmode 0 (MAXN), GPU 1300.5 MHz, fp32**, 7
interleaved rounds, SmolVLA's own path -- two 512x512 tiles, one per camera, through the first 16
text layers:

| res | prefix (ms) | IQR | vision | text | seq_len | d @20Hz | d @30Hz | L_est (ms) |
|---|---|---|---|---|---|---|---|---|
| **512** | **185.7** | 0.6 | **157.3** | 37.1 | 133 | **5** | **7** | 204 |
| 384 | 104.5 | 1.0 | 85.9 | 41.7 | 93 | 3 | 4 | 115 |
| 256 | 51.4 | 0.6 | 38.3 | 36.2 | 53 | 2 | 2 | 57 |

Three readings:

1. **The gate passes.** `L_est = 204 ms` is d=5 in sim units (20 Hz) and d=7 on the real rig
   (30 Hz), both inside the flat region (d ≤ 10). Even allowing a generously slower action expert
   than the Mac's 29 ms/step, L stays under 250 ms. **The deadline does not bind on real hardware
   either**, which is what the sim result predicted and what the EMC-cap re-ranking depends on.
2. **The AGX is ~1.5x faster than the M2 on this workload** (185.7 ms vs 282 ms), so the Mac was
   the pessimistic platform, not the optimistic one.
3. **Vision is 85% of the prefix** (157.3 of 185.7) -- measured on the target hardware, independently
   confirming the Mac's depth result. This is why truncating VLM layers moved the prefix only 12%:
   the text stack is 37 ms of a 186 ms total, so even deleting it entirely caps the win at 20%.

**A trap worth recording.** The first attempt went through `AutoProcessor` and measured **3405 ms,
identical at every requested resolution to within 1 ms**. The processor defaults to
`size={'longest_edge': 2048}` with `do_image_splitting=True` and `max_image_size=512`, so it
upscales each frame to 2048 and splits it into 17 tiles -- 34 vision forwards instead of 2, and the
requested resolution never reaches the model. SmolVLA never uses that path; `prepare_images` calls
`resize_with_pad(img, 512, 512)` and feeds one tile per camera. The flat-in-resolution column is
what gave it away, which is the same tell that caught the thermal drift in `knob_screen.py`: when a
knob moves nothing at all, suspect the plumbing before the knob.

### What step 2 still cannot answer

- **The action expert's per-step cost on the AGX**, which is the K-dependent half of L. The Mac's
  29 ms/step does not transfer: the expert is compute-bound while the prefix is
  memory-bandwidth-bound, and the two scale differently across devices. `L_est` divides the measured
  prefix by the Mac's 0.91 prefix share and is labelled an estimate everywhere it appears.
- **Power.** `tegrastats` rails need sudo, which is not passwordless on the AGX, so nothing here is
  a watt. The full G8 sweep (knobs x power states) needs either passwordless sudo or someone running
  it on the board.
- **Whether the budget is 10 steps or 500 ms.** Measured at LIBERO's 20 Hz where they coincide. At
  the real rig's 30 Hz, 10 steps is 333 ms and 500 ms is 15 steps, so d=7 leaves either 3 or 8 steps
  of headroom. That factor decides how much latency the power knobs may spend.

## Finding: RTC at a fixed d (2026-11-29, SUPERSEDED)

**Superseded by the section above.** Every cell here ran at a `d` imposed on the naive
time base, and the 0/10 plain-chunking cells it compares against are an artifact of
that. The RTC-vs-plain contrast is real but misattributed: the win is chunk
re-indexing, not guidance. Kept for the paired tests and for the resolution and
depth results, which are unaffected. Note also that only **9** of its 11 cells ran --
the script was edited while bash was still reading it, which silently dropped the two
appended attribution cells; they were re-run in sweep 3.

Sweep 1 (`sim/run_knob_sweep.sh`, 11 cells x 10 episodes, seeded from 1000 so every cell is paired
with `results/staleness.csv` on both init state and sampling noise). Read with
`analysis/knob_compare.py`.

| cell | d | success | 95% Wilson | L_med (ms) | median steps | E_act / success (J) |
|---|---|---|---|---|---|---|
| plain, K=1 | 0 | **7/10** | [40%, 89%] | 305.8 | 78 | **291.3** |
| plain, K=1 | 2 | 4/10 | [17%, 69%] | 306.1 | 280 | 736.6 |
| plain, K=1 | 7 | 0/10 | [0%, 28%] | 308.6 | 280 | inf |
| plain, K=5 | 7 | 0/10 | [0%, 28%] | 430.0 | 280 | inf |
| **RTC, K=1** | 7 | **2/10** | [6%, 51%] | 314.6 | 280 | 2085.8 |
| **RTC, K=5** | 7 | **6/10** | [31%, 83%] | 995.1 | 223 | 507.3 |
| 256 px, both, K=1 | 0 | 0/10 | [0%, 28%] | 137.6 | 280 | inf |
| 128 px, agentview | 0 | 0/10 | [0%, 28%] | 89.0 | 280 | inf |
| 128 px, wrist | 0 | 0/10 | [0%, 28%] | 89.9 | 280 | inf |

Paired exact McNemar on the shared init states:

| comparison | discordant | p |
|---|---|---|
| RTC vs plain, **K=5**, d=7 | 6-0 for RTC | **0.0312** |
| RTC vs plain, K=1, d=7 | 2-0 for RTC | 0.5000 |
| K=1 -> K=5 **under RTC**, d=7 | 4-0 for K=5 | 0.1250 |
| K=1 -> K=5 under plain, d=7 | 0-0 | 1.0000 |

### What is established

**RTC converts a dead operating point into a working one, and that result is significant at n=10.**
At d=7 plain chunking is 0/10 at both K=1 and K=5. RTC at K=5 is 6/10, against a no-delay
baseline of 7/10 -- it very nearly recovers the synchronous success rate at the delay the hardware
actually imposes. Six discordant pairs, all in RTC's favour, none against, p=0.0312. This is the
first knob in the project that has moved success at a resolved significance level, and it is the
only one that attacks the binding constraint rather than working around it.

**Resolution is a cliff, not a gradient.** This is the sharper version of the earlier result. Even
the *mild* step, 512 -> 256 px with both cameras kept, scores 0/10 at **d=0**, with the delay
removed entirely. So the loss is not staleness and not a gradual degradation that could be traded
against latency -- the checkpoint simply does not work at any resolution other than the one it was
fine-tuned at. The screen's tripwire (8.6-11.0x the sampling-noise floor on every off-nominal cell)
called this correctly and saved the rollouts that would otherwise have gone into the camera-subset
cells at 128 px. Resolution is closed.

### What is suggested but NOT established

**K may stop being degenerate under delay.** Under RTC, K=1 -> K=5 goes 2/10 -> 6/10, four
discordant pairs all favouring K=5; under plain chunking at the same d it is 0/10 -> 0/10. The
interaction is the right shape for the mechanism -- RTC's guidance is applied *during* flow
integration, so it can only use the steps K provides, and with K=1 there is a single Euler step for
the correction to act on. But p=0.1250 is not a result. The earlier power calculation applies:
separating 20% from 60% needs roughly n=24 paired, so this needs the cluster, not this Mac.

If it survives n=24 it is the most valuable single finding available to the project, because it
restores the knob the whole method was built around *with a measured mechanism*: K buys delay
tolerance, not sampling fidelity, and only when there is delay to tolerate. That also explains the
earlier negative result rather than contradicting it -- every published K ablation, and our own G7,
runs synchronously at d=0, where there is nothing for the extra steps to correct.

### The caveat that limits all of it: d was imposed, not measured

Every cell ran at an explicitly imposed `--async-delay` so that the comparison against the measured
0/10 baseline was paired on d. That is the right experiment for isolating RTC's effect and the
wrong one for siting an operating point, because **RTC at K=5 measures L = 995 ms, which is d=19,
not d=7.** The K=5 cell is therefore being run at less than half the delay it actually causes. Two
honest readings, and they differ:

- **At equal d**, RTC works and K helps it. Established for RTC (p=0.0312), suggested for K.
- **At each configuration's own latency**, only the K=1 RTC cell is self-consistent (L=314.6 ms is
  d=7, which is what it was run at), and it scores **2/10, p=0.5000 -- not established.**

The self-consistent K=5 cell is d=19, which is in the region where plain chunking scored 0/10 at
n=10 across four separate delays. RTC's authors report their method holding "up to +200ms" and
working at delays above 30% of chunk duration; d=19 is 950 ms against a 2.5 s chunk, i.e. 38%,
past the range they report. It is running now as the first cell of sweep 2, and it can retract the
headline.

### What this does to the metric, which is the point of the project

`E_act / success` is the column that makes the trade visible, and it does not flatter RTC:

- 291.3 J at d=0 -- the cheapest success available, and unreachable on real hardware.
- 2085.8 J for RTC at K=1, d=7 -- **7.2x worse than the baseline.** It succeeds rarely and pays a
  full 280-step episode for each failure.
- 507.3 J for RTC at K=5, d=7 -- 1.74x the baseline, and the only finite number at d=7.

So at the real operating point the choice is between **no successes at all** and **507 J per
success**, and getting the 507 J requires K=5, which costs 995 ms of latency. That is a genuine
two-sided trade between compute, delay and energy per success -- the first one this project has
measured. It is exactly what was missing when K=1 won on compute, success and energy
simultaneously, and it is what a controller would have something to do with.

It also lands precisely where the metareasoning paper says adaptive compute pays: there is now
exploitable variation, and it exists *because* the objective counts failed attempts.

## Knob candidates from the literature (2026-11-29)

Everything below is **self-reported by its authors**, on their hardware and their baselines, and
none of it is reproduced here. Speedups across these papers are not comparable to each other: they
use different models, baselines and GPUs. They are listed because they say which knobs exist and
which have already been taken, not as evidence about our setup.

### Two papers already do the algorithmic half of LoopWatt, and both leave the energy axis open

**VADF** (Yu et al., arXiv 2604.15938, 17 Apr 2026, preprint) is the closest prior art to the
original LoopWatt controller. It adapts **denoising steps and action horizon jointly, per task
stage**: `N_a` in [8,16] and `N_d` in [20,40], chosen per stage by a zero-shot Qwen2-VL-7B stage
classifier that is re-run periodically with the previous stage cached. Training-free, no
architecture change. Reported: Push-T DDIM 79.8 ms/step at 25 steps -> 64.8 ms at 18.5 effective
steps, 12.5 -> 15.4 Hz, success 82.7% -> 83.3%; real-world average 44.3% -> 75.6% on a diffusion
policy.

That is our "phase-aware joint selection of K and T_a", published, with a better phase detector
than our predicate labeller. What it does **not** do, and this is the whole of our remaining
contribution:

| axis | VADF | LoopWatt |
|---|---|---|
| metric | latency, Hz, speedup | **watts and joules**, energy per *successful* task |
| hardware | RTX A6000 / RTX 5880 Ada workstation | **Jetson AGX Orin / Orin Nano**, measured rails |
| power state | not a knob | **DVFS, EMC, nvpmodel are knobs** |
| execution model | synchronous per step | **asynchronous, d = ceil(L/dt), deadline binds** |
| actuator energy | not measured | measured in sim (H4) |

VADF's abstract names "frequent inference timeout failures" as motivation but the method never
models a timeout, a deadline, or staleness. So the gap is not a technicality: the thing that makes
our knobs couple -- latency turning into staleness turning into failure -- is exactly what the
closest prior work leaves out.

**Learning Robot Metareasoning** (Magnino et al., arXiv 2610.23662, 16 Oct 2026, preprint) is the
more useful of the two, because it is partly a **negative** result and it names the condition under
which adaptive compute pays. Its budget is the commitment length `h` -- our T_a -- chosen per
decision epoch by PPO, with MPPI/CEM planning cost scaling in `h`. On 3D Push-T:

> "the learned policy converges to a constant budget matching the best fixed baseline"
> "the policy collapses to h=8 everywhere, matching the best fixed baseline"

Their explanation, quoted, is a checklist of why an adaptive controller finds nothing to do:

> "planning and execution share exact dynamics, the system is fully observed and disturbance-free,
> and the objective does not reward computational savings or earlier arrival, leaving little
> incentive for frequent feedback"

and the condition, stated twice:

> "online adaptation is highly beneficial when exploitable budget variation exists"
> "adaptation is unnecessary when the nominal task provides little exploitable variation"

This is the published form of what we measured twice: a 1.0%/2.6% decoupling gap on the power grid,
and K=1 winning on compute, success and energy simultaneously. **We were in the no-variation
regime, and now there is a citable name for it.** Two consequences for the controller:

1. **Our objective is the one thing we have that they did not.** They say adaptation failed partly
   because "the objective does not reward computational savings". `E_succ` does, by construction.
   That is a testable prediction, not a defence: swapping success-only for energy-per-success
   should move the argmin, and if it does not, the controller has no justification.
2. **Variation has to be designed in, and staleness is where it comes from.** Their adaptive wins
   are where staleness bites unevenly -- for cable flight, "the stiff, underactuated dynamics
   punish staleness via open-loop system divergence". Our own staleness cliff (7/10 -> 0/10 between
   d=0 and d=5) is the same mechanism. So the task and the knob must be chosen so that **staleness
   sensitivity differs across phases**, which is a sharper version of G8 than "does the argmin
   clock move".

Both papers are preprints with no stated venue, so treat the numbers accordingly.

### The knob we should have been screening: token count, not resolution

Our resolution knob failed in the way the screen's tripwire predicted -- 128 px scored 0/10 at
**d=0**, with the delay removed, so the loss is accuracy and not staleness. The literature says why
and what to do instead: the target is the **number of vision tokens**, and resolution is a crude
and out-of-distribution way to reach it. Native resolution keeps the vision encoder in
distribution; pruning or caching tokens cuts the prefix without changing what the encoder sees.

All of these are **training-free** and several report on LIBERO, which is our benchmark:

| method | arXiv | knob | reported |
|---|---|---|---|
| **VLA-Cache** | 2502.02175 (NeurIPS 2025) | per-layer **reuse ratio** for static visual tokens' KV, set by attention entropy; task-relevant tokens recomputed | ~1.7x, +15% control frequency, "negligible" success loss, on LIBERO + SIMPLER + real robot |
| **FlashVLA** | 2505.21200 | token pruning + action reuse; retains 62.5% of tokens | -55.7% FLOPs, -36.0% latency, -0.7% success, 4 LIBERO tasks |
| **SpecPrune-VLA** | 2509.05614 | action-aware self-speculative pruning | 1.57x vs OpenVLA-OFT, 1.31x vs pi0, LIBERO |
| **ActPrune** | 2611.08827 | action-grounded token pruning | up to 1.61x, -59.5% FLOPs, LIBERO + VLABench |
| **EfficientVLA** | 2506.10100 | language-layer pruning + token pruning + action-head caching | reports that token pruning **alone** gives only 1.21x because memory bottlenecks are unaddressed; separately that retaining 22% of tokens is "near-lossless" |

Three things to take from this table rather than its speedups:

- **VLA-Cache is the correct version of the prefix-reuse knob we killed.** Whole-prefix reuse fails
  because `embed_prefix` carries the state as well as the images, so reusing it is open-loop
  execution. VLA-Cache reuses *per token* and recomputes the task-relevant ones, which is the
  "stale vision, fresh proprioception" variant already noted as Tier 3 -- except it is published,
  training-free, and evaluated on LIBERO. The **reuse ratio is a continuous knob** on the dominant
  cost, which is exactly what the screen says we need and what K is not.
- **EfficientVLA's caveat is the one that should worry us.** Token pruning alone bought them only
  1.21x because the bottleneck was memory, not arithmetic. Our own screen is consistent with that
  reading: the prefix is memory-bandwidth-bound, the action expert is compute-bound, and the two
  have different optimal clocks -- which is the mechanism G8 was written to test. A token knob and
  a clock knob pulling on different resources is the coupling H1 needs.
- **A -0.7% success cost at -36% latency is the trade our resolution knob failed to make.** If a
  pruning method holds up at d=2, it converts directly into the delay budget that decides success.

### Compute-buys-accuracy knobs, for the direction K refused to go

- **RTC** (Black et al., arXiv 2506.07339, NeurIPS 2025) -- implemented here as `RtcPolicy`. The
  authors report synchronous inference degrading sharply with delay while RTC "stays unchanged up
  to +200ms", with chunks of 50 actions ~= 1 s, and real results on pi0.5 at delays above 300 ms,
  "over 30% of the model's chunk duration". Our d=7 is 350 ms against a 2.5 s chunk, i.e. 14% of
  chunk duration, which is inside the range they report working.
- **Training-time RTC** (arXiv 2512.05964) conditions on action prefixes during training instead,
  removing the inference-time guidance overhead, and the authors report it beating inference-time
  RTC at **higher** delays. Relevant later: it is the upgrade path if guidance cost becomes the
  binding term, but it needs a retrain, so it is not a knob we can turn this term.
- **BID** (Liu et al., arXiv 2408.17355, ICLR 2025) -- sample N chunks and select by backward
  coherence and forward contrast. Reported over 2x success in a stochastic setting, and the authors
  note it "benefits significantly from large batch sizes". The direct inverse of T_a and the one
  knob where more compute genuinely buys accuracy. **Caveat specific to us:** N is a batch, and
  batching changes per-inference energy completely, so BID cannot be power-measured single-stream
  the way the rest of the grid is. It is a success-rate knob we can measure and an energy knob we
  cannot, at least not without reworking stage 1.
- **DASIP** (arXiv 2511.20906) -- a difficulty classifier choosing step budget, solver variant and
  ODE-vs-SDE per control cycle; 2.6-4.4x less computation at comparable success, in simulation.
  Worth reading for the classifier design, which is the part of the controller we have not built.
- **DeeR-VLA** (Yue et al., arXiv 2411.02359, NeurIPS 2024) -- multi-exit MLLM with early
  termination, and thresholds **solved from an explicit compute and memory budget** via Bayesian
  optimisation; reported 5.2-6.5x LLM compute and 2-6x LLM GPU memory reduction on CALVIN. This is
  the strongest knob on the dominant cost of all of them, because exit depth scales the prefix
  itself, and it is the closest published thing to a budget-constrained controller. It needs
  multi-exit training, so it is not available this term -- but it belongs in related work, and a
  later paper (DySL-VLA) criticising early exit for "discarding crucial information" is the
  counter-argument to cite with it.

### Revised ranking (updated 2026-11-30, after sweeps 1-5)

Every free knob has now been tested and the free list is empty. What is left all costs code or a
retrain, and the ordering is by what each one would buy if it worked.

1. **Delay conditioning, or training-time RTC** (arXiv 2512.05964). Retrain-gated, and the only
   candidates aimed at the constraint we actually measured. The d>10 wall is the policy failing to
   predict far enough ahead; conditioning on `d` is the direct fix and training-time RTC is the
   published version of it, reported by its authors to beat inference-time RTC *specifically at
   higher delay*. Nothing free remains in this family -- RTC's inference-time guidance was tested
   at d=14 and d=20 across both schedules, two weights and two K, and returned 0/10 everywhere.
2. **Action blending at the chunk switch.** Small code, no retrain. Hard-pinning the committed
   prefix is what the re-indexing already does; blending the old chunk into the new one over a few
   steps is the cheap variant and the only untested free-ish idea left.
3. **Encoder-side token reduction**, *not* decoder-side. The depth result relocated the cost: the
   prefix is the SigLIP vision encoder, and truncating 16 VLM layers to 4 moves it only 12%. So
   VLA-Cache, FlashVLA and EfficientVLA-style pruning, which all act after the encoder, can reach
   only that 12% -- exactly what EfficientVLA reports ("token pruning alone yields only 1.21x").
   This demotes the knob that looked best in the literature. What would work is caching the
   *encoder output* across timesteps, which is a staleness trade, not a free lunch, and lands back
   on item 1.
4. **BID** (arXiv 2408.17355), if a success-rate-only result is acceptable for one knob. Its N is a
   batch, and batching changes per-inference energy, so it cannot be power-measured single-stream.
5. **Early exit** (DeeR-VLA), as related work. A knob only with a multi-exit retrain, and the
   depth result predicts the ceiling is low anyway unless the exits are in the vision tower.

**What is NOT on this list, and should be:** the question of whether there is any knob left that
couples to a power state. T_a is settled -- the deadline does not bind, so T_a is nearly free and
has no accuracy cost inside the feasible region, which means it cannot be the coupling knob either.
Latency is closed. Staleness tolerance is retrain-gated. So the honest position is that **no
algorithmic knob on this checkpoint trades accuracy for compute in a way a controller could
exploit**, and the next experiment should test whether that is a property of SmolVLA or of the task
-- which argues for the custom insertion task, or for returning to a diffusion policy where VADF
(arXiv 2604.15938) reports N_d in [20,40] mattering.

## Task

**Today: a stock LIBERO task.** `smolvla_libero` is fine-tuned on LIBERO's suites, so a stock task
is the only thing it can score above zero on, and it needs no demos and no training. Prefer a task
with a precision-critical terminal phase (stacking, place-on) so inference demand is uneven across
the episode — that unevenness is what phase-aware switching exploits.

**Later: a custom insertion task.** Closer to the real peg insertion, and the honest analog of our
eval. It is out of distribution for the pretrained checkpoint, so it is gated on collecting demos
and fine-tuning. Authored as a BDDL task; robosuite's own `NutAssembly` is a nearer-to-hand
alternative if authoring BDDL proves slow.

## Policy

Do **not** fine-tune the SO-100 diffusion checkpoint onto LIBERO. Different robot, different action
space (6-DoF joint targets vs 7-DoF OSC pose + gripper), different cameras; nothing transfers that a
pretrained vision encoder does not already give. K is a property of the sampler, not the weights,
so the knob survives a change of policy family — that portability is the reason the method is worth
anything.

Observation shape: the checkpoint takes `observation.images.image` and `observation.images.image2`
at **256x256** and `observation.state` at 8, and internally pads images to 512x512 for SmolVLM2.
So render at 256. Render resolution trades against *sim* speed only; it does not change inference
cost, because the 512 resize is fixed.

## Actuator energy (H4), measurable for the first time

H4 says a meaningful share of savings comes from fewer or shorter attempts, so SoC-only accounting
misranks configurations. It has never been tested: the real rig has no INA260 shunt, actuator
energy was unmeasured, and P2 dropped the hypothesis. MuJoCo reports exact joint torque and
velocity every control step, so sim is the first place it can be measured at all.

### Why it is not a side quest

**A stalled arm burns actuator power while burning no motion.** When the policy misses a chunk
deadline the arm holds its last commanded pose. Velocity is zero, so mechanical power is zero --
but holding a load against gravity draws current, and current costs `I^2 R` whether or not
anything moves. SoC-only accounting scores that stall as free.

That is the deadline coupling again, arriving through the actuators instead of the SoC, and it
pushes the same way: deadline-missing configurations are worse than the compute numbers alone say.
It also compounds through the `E_succ` denominator, since a failed attempt pays actuator energy for
its whole duration and returns no success.

The gripper matters for the same reason. A closed gripper holding an object is a sustained stall
current for the entire transport phase -- zero velocity, nonzero current -- which makes actuator
power strongly **phase-dependent**. Phase-dependent actuator cost is a second, independent reason
to switch per phase, alongside phase-dependent inference demand.

### Scope: a correlated proxy, refined as we go

This is **not** a 1:1 model of the SO-100's servos and does not need to be. The claim under test
is that actuator energy changes which configuration wins -- a question about **ranking**. A metric
that tracks real actuator draw monotonically answers it. Exact watts are not required, and the
model improves as calibration data arrives.

`sim/servo_power.py` emits `e_actuator_j` directly and that is the number to use. It also logs
four raw integrals beside it, per episode and per phase, so the constants can be re-weighted later
without rerunning a single episode:

| quantity | units | definition |
|---|---|---|
| `e_mech_j` | J | `sum max(0, tau . omega) dt` — useful mechanical work |
| `e_brake_j` | J | `sum max(0, -tau . omega) dt` — dissipated resisting motion |
| `s_tau2` | N²m²s | `sum tau^2 dt` — the copper-loss integral |
| `t_active_s` | s | episode duration — the quiescent integral |

Electrical energy is then an **analysis-time** choice, applied post hoc with no rerun:

```
E_actuator = e_mech_j / eta  +  s_tau2 * R / kt^2  +  n_joints * P_quiescent * t_active_s
             mechanical        copper (I^2 R)        electronics, paid while powered
```

This follows the repo rule that raw measurements are the provenance record and corrections live in
analysis. One rollout set survives recalibration, and the three terms can be reweighted to ask how
sensitive the ranking is to constants we do not know well.

### Calibrating it for real

The STS3215 reports present current and present voltage over the bus, so `kt`, `R` and
`P_quiescent` can be **fitted on the real SO-100** rather than taken from a datasheet:

1. Command a known holding torque at zero velocity across a range of loads. Velocity is zero, so
   the mechanical term drops out and the fit isolates `R/kt^2` and `P_quiescent`.
2. Sweep velocity under a known load for the transmission efficiency `eta`.
3. Cross-check against total bus current at the supply.

Until that is done every preset in `servo_power.py` is an **estimate and labelled as one**
(`measured=False`). The same discipline as the hardware grid: the model's *form* is validated on
real hardware even though it is evaluated in sim.

### What it can and cannot answer

It answers "does adding actuator energy change the ranking of (K, T_a, S)?" -- which is H4. It
does not answer "the SO-100 spends X joules per insertion"; only the INA260 rig, still unbuilt,
does that. Two known sources of error, both acceptable for a ranking metric and both reduced by
the calibration above: Panda torques are not SO-100 torques, and the SO-100's servos are
position-controlled with an internal PID while the sim Panda is torque-controlled, so during fast
motion a real servo's current is driven by position error and exceeds the quasi-static tau.

## Where inference runs

Two deployments, one rollout implementation. The latency and power source is an interface:

- `TableLatency` — looks `L` and `P` up from the measured Jetson grid and injects the delay into
  the sim loop. Runs anywhere, scales to any CPU box, needs no board. This is the local Mac demo
  and the way to get statistical power cheaply.
- `JetsonLatency` — a real socket to a board that runs the policy and reports `tegrastats`. One
  board per sim worker. This is the cluster target.

Building both from the start means the Mac demo and the cluster share rollout code, and the table
version can be validated against the real one rather than assumed.

Note that **parallel rollouts cannot measure power.** Batching inference across workers changes
per-inference energy completely. Power stays single-stream on real hardware; parallelism buys
success-rate statistics. That is the same separation the two-stage method already assumes.

## Teleop track (for the custom task)

LIBERO's embodiment is a Franka Panda under `OSC_POSE`: the action is
`[dx, dy, dz, drx, dry, drz, gripper]`. The SO-100 leader is 5-DoF plus a jaw, so joint mapping is
impossible — but OSC takes end-effector deltas, so the path is leader FK -> EE pose -> delta -> OSC.
That is how robosuite's spacemouse device already works; subclass `robosuite.devices.Device` and
implement `get_controller_state()` returning dpos, rotation, grasp, reset. SO-100's 5 DoF gives
full position and 2 of 3 rotations; pin roll, which is acceptable for a top-down insertion.

Estimate: ~150 lines plus a URDF FK, 1-2 days. Only needed for the custom task.

## Environment

lerobot requires Python >= 3.12. LIBERO's upstream `requirements.txt` pins `numpy==1.22.4`,
`transformers==4.21.1` and `gym==0.25.2`, none of which survive 3.12 or SmolVLM2 — **do not use it.**
Install `hf-libero` instead: it is the maintained repackaging, a pure-Python wheel with loose pins
(`robosuite==1.4.0`, `bddl==1.0.1`, `mujoco<3.9`, `gymnasium>=0.29`), and it coexists with modern
lerobot.

lerobot's own `libero` extra carries a `sys_platform == 'linux'` marker, so `pip install
lerobot[libero]` installs **no environment at all** on macOS. Install `hf-libero` explicitly. That
marker is also a warning: Mac rendering is untested upstream, and robosuite 1.4.0 offscreen GL on
arm64 (CGL via `MUJOCO_GL=glfw`, not EGL) is the most likely thing to break.

Parallel workers must use the `spawn` start method. GL contexts do not survive `fork` on macOS.

See `sim/README.md` for the commands that actually worked.

## Open questions

- Which stock task clears G7? Needs the sweep to answer; stacking and place-on are the candidates.
- Does prefix-cache reuse degrade success gracefully, or fall off a cliff? Determines whether it is
  usable as a second knob.
- Does the argmin clock move further under SmolVLA than under the UNet? This is H1's mechanism and
  the reason for the whole pivot; it needs a `chunk_bench` run with SmolVLA on the Jetson.
- Does SmolVLA fit the Orin Nano's 8 GB at fp16, and at what latency?
- How do sim phase predicates line up with the six phases used on the real rig
  (approach / grasp / transport / insert / release / retreat)?
