# Checkpoint review — LoopWatt — 2026-11-18

Scope: everything since the P2 update for Prof. Wan (13 Nov), which is
[`p2-wan-update.tex`](https://github.com/sucrammal/LoopWatt-documentation) in the
documentation repo. Every number below was recomputed from the committed CSVs in
`results/`, not carried over from P2. Audit scripts are in the session scratchpad;
the queries are simple enough to re-run from `results/` directly.

---

## Executive summary

LoopWatt set out to show that choosing a diffusion policy's inference budget (`K`, `T_a`)
and the board's power state `S` **together**, per task phase, lowers energy per
*successful* task. Since P2 we added 15 held-out episodes, a compounding-aware drift
instrument, a 20-trial ordinal ladder, and an Orin Nano power grid (commit `f6c63b6`).

**The single most important change is that the Nano grid lets us price the joint claim on
a second board, and the price is small.** The energy-optimal clock does move with `K` and
`T_a` — four distinct optima on each board — which is H1's stated mechanism. But tuning the
two axes *independently* already captures almost all of it: the decoupling gap is
**0.080 W (1.0%) on the AGX** and **0.138 W (2.6%) on the Nano**. The argmin moves; it does
not move far enough to pay.

**Three numbers from P2 do not survive the audit**, all in the same direction — they made
our strongest claim look stronger than it is:

1. P2's per-phase delay profile ("approach +35% at `d`=6, insert +10%") is from the
   **training-episode** sweep, and the +35% is at `d`=8, not `d`=6. On the held-out
   episodes the spread is approach +28.9% vs insert +19.9% — **1.45×, not 3.5×**.
2. The claim that *insert is delay-insensitive* — the cornerstone of the proxy-inversion
   argument — **is an overfitting artifact**. On training episodes insert saturates
   (+9.8% at `d`=6, still +11.0% at `d`=16). On held-out episodes it climbs all the way
   (+19.9% → +53.8%). The flatness was memorisation, not a property of the phase.
3. The headline 8.01 W is the best *runtime-switchable* state. The cheapest stall-free
   configuration in the whole AGX grid is `MODE_15W_gpu306 K=4 T_a=32` at **7.31 W**,
   8.6% cheaper, excluded from the headline only by a regex in `join_table.py`.

**Verdict.** The power-grid work is solid and now replicated across two boards. The joint
claim (H1) survives as a mechanism and dies as a saving. The policy is not viable at
20% success, and no offline instrument we have can see the thing that is failing. The
honest contribution is a negative result about joint tuning plus a methodological result
about offline proxies — both well supported — and the path forward should be chosen to
make *those* publishable rather than to rescue the original framing.

---

## What we set out to prove

From `proposal/proposal.tex`, verbatim:

> **(H1)** The energy-optimal power state changes with $K$ and $T_a$, and the optimal
> $(K, T_a, S)$ differs across phases, so independent tuning misses savings. We map the
> best power state over the $(K, T_a)$ grid for each phase, and report the per-phase
> decoupling gap $E_{\text{decoupled}} - E_{\text{joint}}$, labeled by which constraint
> binds (deadline, staleness, or neither), to show where the savings come from.
> **(H2)** LoopWatt has lower $E_{\text{succ}}$ than baselines 0 and 4, falsified if the
> 95% bootstrap interval on the difference includes zero.
> **(H3)** Its success rate is within a margin $\delta$ of Static-Max, with $\delta$ fixed
> from pilot data by Nov 23.
> **(H4)** A meaningful share of savings comes from fewer or shorter attempts, so SoC-only
> accounting misranks configurations.

**Drift worth naming.** P2 silently renumbered these. P2's "H1 joint / H2 phase-aware /
H3 offline proxy" is *not* the proposal's H1/H2/H3 — the proposal's H2 is a
bootstrap-falsifiable claim about $E_{\text{succ}}$ against baselines 0 and 4, and its H3
is a success-rate margin $\delta$ that was supposed to be fixed from pilot data **by
23 November, five days from now**. Neither has been tested. The proposal also has an H4
that P2 dropped entirely.

This review uses the **proposal's** numbering and flags where P2's restatement maps onto
it. Keeping these aligned is what will let the midterm diff against both documents.

---

## Where each hypothesis now stands

| | Status | Evidence |
|---|---|---|
| **H1** (joint ≠ decoupled) | **Mechanism confirmed on two boards; the saving is ~1–3% and does not justify the claim** | The argmin power state moves with $(K,T_a)$ on both boards — 4 distinct optima on the AGX (`50W/gpu306`…`gpu612`), 4 on the Nano (`gpu306`…`gpu714`). But $E_{\text{decoupled}} - E_{\text{joint}}$ = **0.080 W (1.0%)** AGX, **0.138 W (2.6%)** Nano. Decoupled tuning captures 97–99%. The per-phase half is untested: we have no per-phase power grid. |
| **H2** ($E_{\text{succ}}$ beats baselines 0 and 4) | **Untested, and currently untestable** | Requires closed-loop trials per configuration. At 20% success the 95% interval on 4/20 is [8.1%, 41.6%]; separating 20% from 40% needs ~100 trials per arm. No comparison we have planned reaches significance. The bootstrap falsification criterion has never been run. |
| **H3** (success within $\delta$ of Static-Max) | **Not started; its own deadline is 23 Nov** | $\delta$ was to be fixed from pilot data by 23 Nov. We have one 20-trial block on one configuration and no Static-Max re-baseline on the chamfered scene. |
| **H4** (savings from fewer/shorter attempts) | **Dropped by P2, and it is the one that now matters most** | At 20% success, $E_{\text{succ}} = 5\times E_{\text{attempt}}$. The success rate is a larger lever than every watt-level knob combined, which is exactly H4's claim. P2 dropped it; this review recommends reinstating it. |
| *P2's "offline proxy" claim* | **Refuted, but with less force than P2 reported** | See the retraction below: the inversion is 1.45×, not 3.5×, and the striking part of it was an overfitting artifact. |

---

## What holds up

Everything in this section reproduced exactly from the committed CSVs.

### The power plateau, and the replicate floor under it

`p_mw` is the duty-cycle mean board power over a 12-second chunk-execution burst, in watts.
On the AGX it is read from the `AGX_MODULE` rail via tegrastats; on the Nano it is
`VDD_IN`. **Those are different rails and are not comparable** — the Nano's VDD_IN includes
carrier-board draw the AGX figure excludes. Compare *shapes* across boards, never levels.

At `K`=4, `T_a`=32, TensorRT, 3 replicates each:

| state | power | sd |
|---|---|---|
| `MODE_50W_gpu306` | 7.9972 W | 0.0082 |
| `MODE_50W_gpu408` | 8.0085 W | 0.0168 |
| `MODE_50W_gpu510` | 8.0770 W | 0.0074 |
| `MODE_50W_gpu612` | 8.1897 W | 0.0241 |

- 306 → 408: **+0.0113 ± 0.0108 W (1.0 SE)** — indistinguishable.
- 408 → 510: **+0.0685 ± 0.0106 W (6.5 SE)** — resolved.

The plateau is exactly two clock steps wide, so down there the delay budget alone picks the
operating point. Median within-cell sd across 96 replicated AGX cells is **0.024 W**; that
is the measurement floor every other power claim in this project should be compared against.

### The chunk deadline model is exact

On all 96 Nano duty cells, `L > T_a × 33.3 ms` predicts whether the cell recorded stalls
with **96/96 agreement, zero disagreements**. The deadline is not a heuristic; it is the
mechanism, and it is what excludes low clocks at high `K`.

### The held-out generalisation gap

Two error metrics, and the difference between them is the whole story:

- **`e_gt`** compares the policy's predicted action chunk against the human's recorded
  action at that frame, normalised by the action standard deviation. External reference, so
  it can tell a good action from a bad one. It **cannot see compounding**: it replays a
  recorded episode and hands the policy the *human's* observation at every frame, then
  resets. Nothing accumulates.
- **`e_joint`** compares the reduced-`K` output against the policy's *own* output at
  `K`=32, same observation, same starting noise. It measures how far the sampler shortcut
  moves the answer — self-consistency — and **cannot tell a good action from a confident
  wrong one**. It reads the v2 train/held-out gap as 1.45× where `e_gt` reads 4.73×.

At `d`=0, `T_a`=16, phase `all`:

| | held-out (n=382) | training (n=488) | ratio |
|---|---|---|---|
| `e_gt`, K=4 | 0.1490 | 0.0315 | **4.73×** |
| `e_gt`, K=16 | 0.1494 | 0.0287 | **5.21×** |
| `e_joint`, K=4 | 0.0148 | 0.0102 | 1.45× |

The policy predicts an action about 15% of an action standard deviation away from the
demonstration on episodes it has not seen, and about 3% away on ones it has. **The gap
widened from v1's 3.19× — the retrain did not improve generalisation.**

### Why `K` is flat, mechanically

`e_joint / e_gt` is the share of total error that is sampling error — the part more
denoising steps could possibly fix:

- held-out: 0.0148 / 0.1490 = **9.9%**
- training: 0.0102 / 0.0315 = **32.4%**

So on unseen data `K`'s *best case* is a 10% improvement. Measured: K=4→16 is **+0.28%**
(it gets very slightly worse), against **−8.96%** on training episodes. `K` is not broken;
it addresses a component that is only a tenth of the problem. Raising `K` moves the action
closer to the policy's own converged answer, and that answer is wrong.

### Drift is contracted everywhere, and `K` does not change that

Drift gain `g` is the ratio of how much the policy's commanded action changes to how much
its observed state was perturbed. Because the actions are **absolute joint positions**, the
scale has meaning: g=0 is fully corrective, g=1 passes error through untouched, g>1
amplifies. Pooled over all `K`, `d` and perturbation scales (n=60 per phase):

| phase | mean `g_chunk` | min | max |
|---|---|---|---|
| insert | **0.647** | 0.592 | 0.718 |
| transport | 0.679 | 0.571 | 0.773 |
| grasp | 0.712 | 0.659 | 0.771 |
| retreat | 0.731 | 0.694 | 0.765 |
| approach | 0.747 | 0.674 | 0.806 |
| release | **0.839** | 0.771 | 0.960 |

No value anywhere reaches 1.0 (max observed 0.960). `K`=4 gives 0.709, `K`=16 gives 0.714 —
**`K` is irrelevant to drift correction too.** Steady-state drift is `e/(1−g)`, a 2.8–6.2×
multiplier on per-step error: large, but a multiplier, not a divergence.

Note the ordering: **insert has the best drift correction of any phase**, and it is where
the arm fails most.

### The ladder localises the failure

20 trials, chamfered block, `slot_v2_diffusion_h64-ema_k4`, scored as highest rung reached:

| transition | rate | Wilson 95% |
|---|---|---|
| reach → grasp | 16/20 = 80.0% | [58.4%, 91.9%] |
| grasp → over slot | 16/16 = 100% | [80.6%, 100%] |
| over slot → contact | 9/16 = 56.2% | [33.2%, 76.9%] |
| contact → insert | 4/9 = 44.4% | [18.9%, 73.3%] |
| insert → retreat | 4/4 = 100% | [51.0%, 100%] |
| **full ladder** | **4/20 = 20.0%** | **[8.1%, 41.6%]** |

The task is solved except the last two centimetres. All of the loss is in two transitions,
and the chamfer gate (70–85%) did not clear. **No single transition is separable at n=20** —
every interval above is 20–45 points wide.

---

## What did not survive the audit

### R1. The per-phase delay profile was measured on training episodes

P2 states the offline proxy ranks `approach` most delay-critical (+35% at `d`=6) and
`insert` least (+10%). Recomputed, `e_gt`, `K`=4, `T_a`=16:

| | `approach` | `insert` | source |
|---|---|---|---|
| P2 as written | +35% @ d=6 | +10% @ d=6 | — |
| `stale_sweep_v2.csv` (**training**) | +28.3% @ d=6, **+35.0% @ d=8** | **+9.8% @ d=6** | ← P2's numbers |
| `stale_sweep_v2_heldout.csv` (**held-out**) | **+28.9% @ d=6** | **+19.9% @ d=6** | the valid measurement |

P2 quoted `approach` at `d`=8 and `insert` at `d`=6, both from the training sweep, and
labelled both `d`=6. On held-out data the ratio is **1.45×, not 3.5×**.

### R2. "Insert is delay-insensitive" is an overfitting artifact

This is the more serious of the two, because it is the mechanism P2 built its sharpest
claim on. `e_gt` relative to `d`=0, `K`=4, `T_a`=16:

| | d=1 | d=2 | d=4 | d=6 | d=8 | d=12 | d=16 |
|---|---|---|---|---|---|---|---|
| insert, **training** | +2.2% | +4.2% | +7.5% | +9.8% | +10.8% | +10.2% | **+11.0%** |
| insert, **held-out** | +3.8% | +7.4% | +13.9% | +19.9% | +26.1% | +38.5% | **+53.8%** |

On training episodes insert's delay sensitivity **saturates after `d`=6 and then goes flat**.
On held-out episodes it climbs monotonically to +53.8%. The flatness was the policy
reciting a memorised insert trajectory, where staleness costs little because the next action
is nearly predetermined. It is not a property of the insert phase.

**What survives.** On held-out data the least delay-sensitive phases are `retreat` (+19.0%)
and `insert` (+19.9%); the most are `release` (+41.0%) and `transport` (+34.8%). Insert is
still below average while being where 56% of attempts die, so the inversion holds
*directionally* — but at 1.45× spread it is much weaker evidence than P2 presented, and
`approach` (+28.9%) is now mid-pack rather than the most sensitive phase.

### R3. The headline optimum is the best *switchable* state, not the best state

`analysis/join_table.py:44` sets `live = tag.str.match(r"^(MAXN|MODE_50W)")`. That regex,
not any measured constraint, is what excludes the 15 W and 30 W power modes from the
headline. Recomputed over the full AGX TensorRT grid, stall-free cells only:

| | configuration | power | vs Static-Max |
|---|---|---|---|
| Static-Max | `MAXN_gpumax K16 T_a16` | 13.59 W | — |
| Hardware-only | `MODE_50W_gpu510 K16 T_a16` | 10.83 W | 20.3% |
| Algorithm-only | `MAXN_gpumax K4 T_a32` | 10.35 W | 23.8% |
| Decoupled | `MODE_50W_gpu510 K4 T_a32` | 8.08 W | 40.6% |
| **Joint (live)** | `MODE_50W_gpu306 K4 T_a32` | **8.00 W** | **41.2%** |
| **Best static** | `MODE_15W_gpu306 K4 T_a32` | **7.31 W** | **46.2%** |

The joint pick reproduces P2's 8.01 W. But a *static* 15 W deployment at the same `K` and
`T_a` is 0.69 W cheaper — 8.6% below the configuration the controller is supposed to find —
and it is stall-free with `L`=129.6 ms (`d`=4, staleness budget `T_a`+`d`=36 ≤ 63).

**This is a direct challenge to the project's framing and it needs an answer in the
write-up, not a footnote.** Either there is a reason a runtime controller cannot enter 15 W
mode (nvpmodel transition cost, or it cannot sustain inference bursts), in which case say
so and measure it; or the honest headline is that a static low-power mode beats the
controller. Caveat: the 15 W cells are **n=1, unreplicated**, from a single run on 25 Oct.
The 0.69 W gap is ~29× the median replicate sd, so the magnitude is almost certainly real,
but it should be replicated before it goes in a paper.

### R4. (Self-correction) The four Oct-24 "outlier" runs are not contamination

During this audit I flagged `20261024_153624/153952/154329/155051` as contaminated — their
latencies run 7–8× the cell median. They are **PyTorch rows**, and my grouping had omitted
the `engine` column. No new contamination exists in `chunk_bench.csv`. The
`grid_defects.py` exclusions (11 mislabelled EMC runs, 1 contended point) remain the
complete set.

---

## What is blocking the result

**B1. The success rate dominates $E_{\text{succ}}$ and starves every statistic.**
At 20% success, energy per successful task is 5× energy per attempt. Lifting 20% → 40%
buys 50% of the metric — more than the entire joint optimisation's 41%. Simultaneously,
every comparison we want to make needs ~100 trials per arm to separate 20% from 40%, and we
can run ~20. *Mechanism:* the metric's denominator is both the biggest lever and the thing
that destroys our power to measure anything.

**B2. The joint claim's payoff is 1–3%, which is smaller than the things we cannot
control.** The decoupling gap is 0.080 W (AGX) and 0.138 W (Nano) against a 7–8 W operating
point. *Mechanism:* the coupling between the algorithm and hardware axes runs through
**latency**, and latency's effect is to exclude low clocks entirely (the deadline), not to
shift the optimum smoothly. Once `K` is low enough that the deadline stops binding, every
clock in the plateau is equivalent and there is nothing left for joint tuning to find.

**B3. Offline evaluation cannot see what is failing.** Both `e_gt` and `e_joint` are
teacher-forced. The one compounding-aware instrument we built (`drift_gain.py`) says the
policy contracts drift in every phase and that `K` changes it by nothing. Four independent
local measurements — lowest `e_gt` (0.0911), most peaked `e_joint`, below-average delay
sensitivity, best drift correction (0.647) — all say **nothing local is wrong at insert**,
and the arm fails there 56% of the time. *Mechanism:* the failure is not a local prediction
error; it is that the policy has never seen the states it reaches.

**B4. `chunk_bench.csv` has no `board` column, and the next join will silently mix two
boards.** The Nano rows are separable only incidentally, by `power_source == VDD_IN`, by the
`MAXN_SUPER_*` tag prefix, or by the 20261118 date. But `join_table.py:44` classifies
`live` with `^(MAXN|MODE_50W)` — and **`MAXN_SUPER_gpu306` matches `^MAXN`**. The committed
`join_table_v2.csv` predates the Nano sweep and is clean; the next run of `join_table.py`
will pull 136 Nano rows in as AGX live states and mix two incomparable power rails. This is
a one-line fix and it should land before anything else.

**B5. The Nano grid has no replicates.** 96 duty cells, one run each. The argmin margins
that establish H1's mechanism are **0.001–0.132 W**, and the only measurement-error estimate
we have (0.024 W median sd, from the AGX) is the same order. The argmin shift is suggestive,
not established, on that board.

**B6. The proxy-inversion finding just lost most of its magnitude.** It was the strongest
methodological claim in the project. At 1.45× rather than 3.5×, with its most striking
component (insert's flatness) revealed as overfitting, it needs either a stronger
instrument or a more careful framing before it can carry a paper.

---

## What we plan to do, in order

Items 1–4 are desk work on data already in the repository. 5–7 need the arm or a training
run.

1. **Add a `board` column to `chunk_bench.csv` and filter `join_table.py` on it.**
   *Cost:* under an hour. *Gate:* re-running `join_table.py` must produce a table whose row
   count and joint pick are unchanged from `join_table_v2.csv`; if either moves, the Nano
   rows were already leaking somewhere else and that needs tracing first.
   **Do this before any other analysis touches the grid.**

2. **Decide and document the `live` vs `static` boundary, and re-report the headline
   against it.** *Cost:* a day, including one measurement of nvpmodel transition cost.
   *Gate:* if an nvpmodel mode change costs less than the per-phase dwell time (~1–3 s at
   our phase durations), then 15 W and 30 W are legitimately switchable and the headline
   becomes 7.31 W; if it costs more, state the transition cost as the reason and keep 8.01 W
   with the static 7.31 W reported alongside as a bound.

3. **Replicate the Nano bottom four clocks, 3 passes.** *Cost:* ~40 min of board time, no
   arm. *Gate:* a clock-to-clock difference counts as resolved only if it exceeds 3× the
   measured within-cell sd. If the gpu306/gpu408 margins (0.029–0.132 W) do not clear that,
   the Nano argmin shift is reported as unresolved, exactly as the AGX plateau was.

4. **The learning curve: retrain on 20 / 40 / 60 / 76 episodes, score `e_gt` on the 15
   held-out episodes.** *Cost:* four training runs, GPU only, no bench time. *Gate:* if
   held-out `e_gt` is still falling by more than 5% between the 60- and 76-episode points,
   dataset size is the binding constraint and the slope tells us how many more to collect;
   if it has flattened, more episodes of the same scene are wasted effort and the problem is
   coverage or capacity.
   **This is the single most decision-changing item on the list and it costs no bench time.**

5. **Re-baseline Static-Max on the chamfered scene and fix $\delta$ (proposal H3, due
   23 Nov).** *Cost:* 20 trials, ~1 hour. *Gate:* $\delta$ is set to the measured
   Static-Max rate minus the lower bound of its own 95% Wilson interval — i.e. we commit to
   a margin we can actually resolve at n=20, rather than one we would like.

6. **Build the causal phase detector and the live `K` switch, then run the phase ablation.**
   *Cost:* `label_phases` is currently acausal (it reads `fast[-1]` and `t_rel`), so this is
   real work — 2–3 days plus 6 × 20 trials. *Gate:* run it **only if** item 4 says more data
   helps, because the per-phase `K` benefit on training episodes is uniform (−10% to −13%)
   and nothing in the data suggests a phase-dependent `K` effect exists to find.

7. **Add `g_last` to `drift_gain.py`.** *Cost:* ~19 min re-run. The recursion
   `δ_{n+1} = g·δ_n + e` needs the gain at the *last* action of the chunk; we recorded
   `g_first` and `g_chunk`. *Gate:* if `g_last` exceeds 1.0 in any phase, the no-amplification
   conclusion is wrong and must be retracted; if it stays below 1.0, the conclusion stands
   and this closes the question.

---

## If those fail

- **The learning curve is flat at 76 episodes.** Then dataset size is not the constraint and
  collecting 150 more is a wasted session. The remaining candidates are coverage (grip
  height and pose vary and are unobservable once grasped — a one-to-many mapping through a
  latent the policy cannot see), capacity, and the absence of recovery demonstrations. The
  cheapest discriminator is to add 20–30% recovery demos to the *existing* 76 and retrain;
  all current demos are clean successes, so the policy has never seen "I am 5 mm off, back
  up" — the exact state compounding error drives it into.
- **The phase ablation shows no phase-dependent `K` sensitivity.** The most likely outcome
  given +0.28%. Then the proposal's H1 second clause is false for this task and we report it
  as a negative result. The contribution becomes what the data already supports: `K` and
  `T_a` are latency knobs that unlock cheaper power states; the deadline, not the power
  curve, is what couples the two axes; and joint tuning buys 1–3% over decoupled on two
  different boards. Three defensible findings with the data already in hand.
- **The 15 W mode turns out to be freely switchable.** Then the headline negative gets
  sharper, not weaker: a static low-power mode beats the controller, and the paper is about
  *when joint control is and is not worth building*. That is a more useful result than a 41%
  number nobody can reproduce.

---

## Candidate pivots

Each keeps the thesis — **energy per successful task for closed-loop policy inference on
edge hardware** — and dodges one specific thing that is biting now.

1. **Make the success rate the dependent variable (reinstate proposal H4).**
   *Dodges B1* by turning the thing that destroys our statistics into the thing we measure.
   At 20% success most joules go into attempts that were already doomed; ask whether failure
   is predictable early from signals the policy already emits (chunk-to-chunk disagreement,
   variance across two diffusion samples, servo `Present_Load`). Inherently closed-loop,
   attacks the dominant term in our own metric, and turns a low success rate into the
   dataset. *Costs:* abandons the per-phase `K` story, and needs an early-abort controller.

2. **Collapse `d` by distillation rather than by clock.**
   *Dodges B2* — if the deadline is what couples the axes, remove the deadline. A one-step
   consistency or shortcut policy drops `d` to 1 at any clock, unlocking the bottom of the
   power grid outright. This inverts the project: design the policy to land in the cheapest
   `d` band instead of tuning a fixed policy against the staircase. *Costs:* a distillation
   training run, and the hardware grid becomes a smaller part of the story.

3. **Successful tasks per joule across architectures rather than power states.**
   *Dodges B2 and B5* by moving to an axis where the effect size is large. We already have
   ACT (51 M) and the diffusion policy (278 M) trained on the same scene, and SmolVLA
   feasibility data in `results/smolvla_feasibility.csv`. If ACT's success rate is
   comparable it wins on joules per success by a wide margin and the power-state question
   becomes second-order. *Costs:* one day of arm time, no new training; and it concedes that
   the power-state axis was the wrong one.

4. **Uncertainty-gated compute instead of phase-gated.**
   *Dodges B3 and B6* — it replaces the phase label (which the offline proxy ranks
   backwards, and which needs a causal detector we have not built) with a measured signal:
   sample the chunk twice with different noise and spend compute where the samples disagree.
   Same thesis, conditioned on something that tracks difficulty rather than on a label we
   cannot compute causally. *Costs:* two forward passes per chunk, which eats some of the
   saving.

**Not pivots — these abandon the thesis and should be labelled as new projects if proposed:**
switching to a different manipulation task to raise the success rate (changes the subject);
and sim-only evaluation with simulated servo power (the energy claim is the thesis, and
simulated watts cannot support it). Sim is still worth running as a *statistical-power
instrument* for the controller question — n=200 per cell instead of n=20 — but the energy
numbers must stay on real hardware.

---

## Open questions

Ordered by how much the answer would change the plan.

1. **Is a static low-power mode a legitimate baseline, or does it disqualify itself?**
   `MODE_15W_gpu306 K=4 T_a=32` beats our best runtime-switchable configuration by 8.6%
   with no controller at all. If that is fair, our headline should be a negative result
   about joint control. Is there a standard argument in the systems literature for why a
   fixed low-power mode is not an admissible baseline for a dynamic controller?

2. **At ~20% success and ~20 feasible trials per configuration, what is the right
   experimental design?** The ordinal ladder paid for itself — the binary rate was
   uninformative while the per-transition rates localised the whole loss to two steps — but
   no single transition is separable at n=20. Is there established practice in manipulation
   for extracting signal at low n, and a principled way to combine rungs into one statistic
   rather than reading five overlapping intervals?

3. **Is there a defensible offline proxy for closed-loop success that we have missed?**
   Both of ours are teacher-forced. We built a compounding-aware one and it closed the
   question rather than reopening it (`g` < 1 everywhere, `K` irrelevant). Is
   chunk-to-chunk disagreement known to correlate with rollout success, or must every
   accuracy claim about `K` go through arm trials?

4. **Given the 4.73× held-out gap on 76 episodes, is more data the right investment?**
   Item 4 above will tell us whether the curve has flattened, but the alternative
   explanation we most suspect is unobservable: the peg's pose in the gripper varies
   demonstration to demonstration and cannot be seen once grasped, so the policy is learning
   a one-to-many mapping through a latent it has no access to. Is a mechanical fixture the
   standard fix, or is there a representational one?

5. **Should the project report the proposal's H1–H4, or P2's renumbered H1–H3?** They are
   not the same hypotheses, the proposal's H2 and H3 have never been tested, and H3's own
   deadline is 23 November. Picking one numbering now avoids an inconsistency across the
   proposal, P1, P2 and the midterm.
