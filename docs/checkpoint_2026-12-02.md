# Checkpoint review — LoopWatt — 2026-12-02

Scope: what to do next given [ActTune](https://arxiv.org/abs/2610.08444) and the verified hardware
results. Audits the numbers the power-table correction touched, grades H1–H4 again, and proposes the
experiment set — including four candidates not in the previous pivot list.

Previous: [`checkpoint_2026-12-01.md`](checkpoint_2026-12-01.md) (four addenda),
[`checkpoint_2026-11-30.md`](checkpoint_2026-11-30.md), [`checkpoint_2026-11-18.md`](checkpoint_2026-11-18.md).

---

## Executive summary

The project set out to build a runtime controller choosing denoising steps **K**, execution horizon
**T_a** and power state **S** per action chunk to minimise energy per successful task. That framing is
largely scooped by ActTune, which defines the same metric, adapts GPU frequency and power cap per
inference call, evaluates on LIBERO and reports up to 76.8%.

**The single most important change since the last checkpoint is that we now have a measured positive
hardware result in a hole ActTune declares itself:** capping the memory clock to 2133 MHz saves
**670.3 mW of idle power** (bracketed, drift 28.1 mW, n=30/cell) and costs **+8.6 ms**, which leaves
the async delay step `d` unchanged. ActTune states *"Comparisons use the same memory frequency"* — it
cannot have this knob by construction.

**Two numbers did not survive this audit.** The **arm:SoC energy ratio falls from 4.1:1 to 3.00:1**
(1.26:1 with the quiescent term zeroed), because it was computed against the understated power table.
And the **core-offlining cells measure nothing**: every sample on `VDD_CPU_CV` is 0 or 242 mW, and the
8-core cell's "8.1 mW" is literally *one* of thirty samples crossing a rounding threshold.

**The recommendation is to stop competing with ActTune and extend it where it declares its gaps**,
with the previously-proposed transferability test demoted from headline to control. Two new
experiments carry the paper: the 2-D (GPU clock × EMC cap) frontier, and **delay-quantisation
packing** — the observation that `d = ⌈L/Δt⌉` is a step function, so every state has free latency
(1.3–21.8 ms measured, Δt/2 = 25 ms expected), and a power scheduler should spend latency up to the
boundary rather than minimise it. ActTune minimises latency under a 10% budget and would miss it.

---

## What we set out to prove

From `CLAUDE.md`, carrying the proposal's numbering
(`../LoopWatt-documentation/proposal/proposal.tex`):

> - **H1 (coupling).** The energy-optimal power state changes with K and T_a, and the optimal
>   (K, T_a, S) differs across phases, so independent tuning misses savings.
> - **H2 (savings).** LoopWatt has lower `E_succ` than baselines 0 (best static) and 4 (decoupled).
> - **H3 (no cost to success).** Success rate within a margin δ of Static-Max.
> - **H4 (actuator energy matters).** A meaningful share of savings comes from fewer or shorter
>   attempts, so SoC-only accounting misranks configurations.

---

## Where each hypothesis now stands

| | status | evidence |
|---|---|---|
| **H1 (coupling)** | **Unsupported in the two knob pairs tested; one pair remains untested and is now the best candidate** | (K, S): 4 distinct argmins across K but a 7% spread, K=1 dominant. (clock, phase): impossible, switching arithmetic. **Untested: (EMC cap, GPU clock)** — and the EMC knob is now verified to move 670 mW, where the GPU clock plateau was the reason H1 failed before. |
| **H2 (savings)** | **Not testable as posed; the controller it names is ruled out** | `t_stable` 1359 ms (mode) / 441 ms (clock), n=40, against a 500 ms chunk. No runtime controller survives to compare against a static baseline. |
| **H3 (no cost to success)** | **Inverted and now quantified — it is the dominant term, not a side condition** | 76% at d≤4 → 4% at d=14, n=50/point paired. One delay step from d=4 raises the arm-only `E_succ` floor 266 → 370 J against a whole-episode SoC budget of ~42 J. |
| **H4 (actuator energy matters)** | **Supported, resolved — but its headline ratio shrank on audit** | Paired `E_succ` ratio 306@d5 / 408@d4 = **1.40× [1.07, 1.89]**, reproduced from raw episodes, and robust across 8 power-scaling combinations. The *arm:SoC ratio*, however, is 3.00:1 not 4.1:1 (see audit). |

---

## Audit: what the power-table correction moved

### Retraction: the arm:SoC ratio is 3.00:1, not 4.1:1

**Metric.** Arm energy per *successful* episode (from MuJoCo joint torques under `PANDA_NOMINAL`)
against SoC energy per successful episode (8 chunks × `E_chunk`). It compares the two halves of
`E_succ` and answers "which dominates". In feelable units: a successful pick-and-place costs about
three times as much in the motors as in the computer. What it structurally cannot see: anything
about calibration — `PANDA_NOMINAL` is datasheet-shaped, and its 18.0 W quiescent constant accounts
for **72.7 J of the 125 J**, i.e. **58% of the arm number is a guess**.

| | arm | SoC | ratio |
|---|---|---|---|
| **recomputed, steady-state power** | 125 J | **41.6 J** | **3.00 : 1** |
| previously quoted | — | — | 4.1 : 1 |
| quiescent zeroed | 52 J | 41.6 J | 1.26 : 1 |

The 4.1:1 figure was computed against the understated power table. The *direction* of H4 is
unaffected — the arm still dominates — but "4:1" should not be quoted again, and the 1.26:1 figure
shows how much of the claim rests on an uncalibrated constant.

### Retraction: the core-offlining cells are threshold crossings, not levels

Every sample on `VDD_CPU_CV` can only read 0 or 242 mW (INA3221 quantises current to 20 mA; at
12.12 V one LSB = 242 mW). Given that, each cell's mean fixes how many samples read one LSB, and the
predicted standard deviation matches the observed to 0.1 mW:

| cell | mean | sd observed | samples at 1 LSB | sd predicted |
|---|---|---|---|---|
| cores12 | 242.6 | 0.0 | **30 of 30** | 0.0 |
| cores8 | 8.1 | 44.3 | **1 of 30** | 44.3 |
| cores4 / cores2 | 0.0 | 0.0 | 0 of 30 | 0.0 |

The real 12→8 change is bounded by half an LSB (121 mW) and could be ~2 mW. `sd = 0.0` over 30
samples means *pinned to one side of a quantum*, not stable. **Every idle `VDD_CPU_CV` figure in this
project must be quoted as "≤1 LSB (242 mW)"**, including the "3.4% of idle" and "1.5% of a 17.1 W
capability" lines that fed the original CPU verdict. The verdict holds on the bound; the decimals
never existed.

### New quantity discovered in the audit: delay-quantisation slack

`d = ⌈L/Δt⌉` is a step function, so each state carries free latency — the distance to its next
boundary:

| state | L | d@20Hz | slack | d@30Hz | slack |
|---|---|---|---|---|---|
| `MAXN_gpu1300` | 98.7 ms | 2 | **1.3 ms** | 3 | 1.3 ms |
| `MAXN_gpu612` | 140.1 ms | 3 | 9.9 ms | 5 | 26.6 ms |
| `MAXN_gpu408` | 178.2 ms | 4 | **21.8 ms** | 6 | 21.8 ms |
| `MODE_50W_gpu408` | 184.4 ms | 4 | 15.6 ms | 6 | 15.6 ms |

Expected slack for an arbitrary L is Δt/2 — **25.0 ms at 20 Hz, 16.7 ms at 30 Hz**. Two consequences,
both new:

1. **EMC@2133's 8.6 ms fits inside the slack at every state above.** That is *why* it is free, and it
   generalises: any knob costing less than the slack is free in accuracy.
2. **The withdrawn d=2 recommendation was on a knife edge.** `MAXN_gpu1300` sits **1.3 ms** under its
   boundary; a 2 ms regression tips it to d=3. Worth stating as a design principle — a configuration
   with no quantisation slack is fragile regardless of its energy.

### Checked and confirmed: what alignment is worth, and its decomposition

Composing the naive (n=10, `results/staleness.csv`) and aligned (n=50, paired) success curves with
the measured steady-state power table:

| | best state | `E_succ` |
|---|---|---|
| naive indexing | `MAXN_gpu1300` (forced to d≤2) | **1128 J** |
| aligned indexing | `MODE_50W_gpu408` (d=4) | **360 J** |

**68% of `E_succ`, of which 97% is the accuracy gain and only 3% is access to a cheaper power state.**
I had hypothesised the "alignment expands the feasible power-state set" effect would be substantial;
**measured, it is 3%.** The cute version of the story is wrong and the plain version is the whole
thing. *Caveat:* the naive curve is n=10 against the aligned curve's n=50, so the 1128 J is much
softer than the 360 J.

---

## What is blocking the result

**B1 — Our power is modelled, ActTune's is integrated.** `E_chunk = P_busy·L + P_idle·(T−L)` from a
two-state fit. That model already failed by 1.82× once. ActTune integrates NVML samples at ~20 Hz
over the episode and cannot be fooled this way. Until we integrate, every energy number carries an
unquantified model error. **This is the cheapest thing that could invalidate everything and it should
go first.**

**B2 — `MAXN_gpu306` still has no steady-state measurement.** H4's 1.40× is robust across scalings,
but the specific state watts-tuning would pick is estimated, not measured.

**B3 — One task, one suite.** `libero_spatial[0]` for every success number.

**B4 — 58% of the arm number is a datasheet guess.** `P_quiescent` = 18.0 W contributes 72.7 J of
125 J. No INA260 rig; G6 never cleared. The arm:SoC ratio swings 3.00:1 → 1.26:1 on that constant
alone.

**B5 — The sub-LSB rail.** `VDD_CPU_CV` at idle is one quantum wide, so no CPU-side idle effect is
measurable on this hardware. Closed by bound, not resolvable by better experiment design.

**B6 — fp16 and the Nano remain environment-blocked.** MPS aborts on mixed-dtype matmul; no AGX env
has both CUDA torch and lerobot; the Nano has no torch at all and is a teammate's shared machine.

---

## What we plan to do, in order

Desk work first, then board, then sim. Gates stated before running.

**1. Integrate power instead of modelling it (B1).** Use `bench/rail_split.py`'s sampler to integrate
measured rail power across a real SmolVLA inference loop at the operating duty cycle, and compare to
the modelled `E_chunk`.
*Gate:* integrated within **10%** of modelled. If it exceeds 10%, the frontier is rebuilt on
integrated power before anything else is published. **Cost: ~1 h board.** *Desk-blocking: yes — do
not run experiments 3–5 before this clears.*

**2. `MAXN_gpu306` on a 25 s steady-state window (B2).** *Gate:* busy power within 1.25× of its
short-window figure, consistent with the 1.16–1.20× seen at neighbouring slow states. **Cost: ~5 min
board.**

**3. The 2-D (GPU clock × EMC cap) frontier — H1's last claimable form.** For GPU ∈ {1300, 816, 612,
408} × EMC ∈ {3199, 2133}, measure latency and steady-state rails; compose with the n=50 curve.
*Gate:* either the `E_succ`-optimal EMC cap **differs across GPU clocks** (that is H1's coupling in a
knob pair that actually moves power), **or** the 2-D optimum beats the best GPU-only optimum by more
than the 0.024 W replicate floor. **Cost: ~2 h board.** *This is the experiment ActTune cannot have
run, because it fixes memory frequency by construction.*

**4. Delay-quantisation packing.** Enumerate knobs by measured latency cost (EMC@2133 = 8.6 ms,
lower GPU clock = measured, fewer VLM layers = measured) and greedily pack them under the state's d
boundary.
*Gate:* the packed configuration beats the best single state by >0.024 W mean **and** d is verified
unchanged by direct latency measurement (not inferred). **Cost: ~3 h board.** *Novel: a power
scheduler should spend latency up to the quantisation boundary, not minimise it.*

**5. Per-call switching on the AGX — the control, not the headline (was P1).** Switch GPU clock
between inference calls from a frozen table, ActTune-style, and measure `E_succ` against the best
static state.
*Gate:* per-call switching must beat the best static state by >0.024 W to be worth anything. The
prediction is that it loses, because clock-switch stabilisation is 441 ms against a 500 ms chunk.
**Cost: ~1 day board.** *Either outcome is publishable; a win would be more interesting than a loss.*

**6. Second LIBERO suite, n=50, d ∈ {2, 4, 8, 12} (B3).** *Gate:* flat region extends to d=4 ± 1 and
collapse by d=12. A different knee means the exchange rate is task-specific and must be reported per
task. **Cost: ~6 h sim.**

**7. The spin detector.** We priced a busy-wait at +551 mW (gate was >200 mW, passed); we have not
shown the real loop spins. Sample the inference thread during the GPU wait.
*Gate:* if `VDD_CPU_CV` during real inference exceeds the sleep reference by >200 mW, there is a
latency-free saving; otherwise the CPU family closes completely. **Cost: ~2 h.**

**8. The INA260 rig (B4).** The only route to a quotable actuator number, and the only thing in the
project no published work has. **Cost: hardware + ~1 day.**

Dropped, with reasons: the EMC knee below 2133 (saturated — 1066 is within 3.4 mW and identical in
latency); core offlining (B5, closed on bound); `bench/emc_probe.sh` (wrong sysfs node, delete);
per-phase switching (arithmetic); further algorithmic knob screens (all 0/10 at d=0).

---

## If those fail

- **If step 1 shows >10% model error**, every energy number is rebuilt on integrated power. That is
  roughly a week and it is the correct response; it would also align our method with ActTune's,
  which is a presentational gain.
- **If step 3 finds no EMC × GPU coupling**, H1 is reported unsupported across three knob pairs and
  the paper's positive content narrows to the single free knob (EMC@2133, −4.1% SoC energy) plus
  quantisation packing.
- **If step 4's packing does not beat the best single state**, the quantisation-slack *principle*
  still stands as an analysis contribution (it explains why EMC@2133 is free) but stops being an
  optimisation result.
- **If step 5 shows per-call switching wins on the AGX**, our transferability critique is wrong and
  the honest move is to report that — it would be the most interesting outcome available, because it
  contradicts our own switching-cost arithmetic and would need explaining.
- **If the INA260 never happens**, the actuator half is labelled simulation-only throughout and H4
  rests on the *ranking* argument alone (1.40×, which is robust) rather than on the arm:SoC ratio.

---

## Candidate pivots

Each keeps the thesis — energy per successful task, embedded hardware, the latency→accuracy channel.

**Pv1. "Two free knobs that per-call GPU scheduling misses on embedded hardware."** *(Recommended; it
subsumes the old P1.)* Positive content: EMC@2133 (verified, 670 mW, free) and quantisation packing.
Negative content: per-call switching cannot pay at 441 ms settling against a 500 ms chunk. Dodges
**B3 and B4** entirely — needs neither a second task nor actuator calibration, because the
comparison is SoC energy and success at a fixed task. *Cost: steps 1–5, ~2 days.* *This is the
strongest available story because it has measured positives and a measured negative, rather than
being a pure null result.*

**Pv2. The delay budget as the object of study** (was P2). Deliverable is the method for finding a
VLA's usable delay budget on a given board, plus the control-rate generality claim: free slack is
Δt/2, so **25.0 ms at 20 Hz, 16.7 ms at 30 Hz, 10 ms at 50 Hz** — the faster the robot, the less free
latency any power scheduler can ever exploit. Dodges **B2 and B4**. *Cost: ~2 days sim.* *Weakness:
RTC and FASTER are circling this; least novel framing.*

**Pv3. `T_a` × power state** (was P3). Mean staleness is `d + (T_a−1)/2`, so T_a trades accuracy
against inference rate, and T_a also sets the chunk period and hence the idle fraction. Never swept.
*Cost: ~4 h sim per T_a, needs a success curve per T_a.* *Demoted below Pv1 because step 3's
(EMC × GPU) pair tests H1 more cheaply and in a gap the literature names.*

**Pv4. The Nano as headline board** (was P4). Adds **B6** rather than removing a bottleneck. Keep only
as a limitation section: its CPU and GPU share one rail (`VDD_CPU_GPU_CV`), so the board structurally
cannot answer the question we would ask it — which is itself worth one honest paragraph.

**Labelled a different project, not a pivot:** the custom insertion task. It would give phases
lasting seconds, the condition under which the per-phase controller could work — but building the
task so the method works belongs in the paper as a *stated condition*, not a work item.

---

## Open questions for an advisor or reviewer

1. **Is "we extended ActTune into the gap it declares" a sufficient framing**, given they published
   first with the same metric on the same benchmark and better headline numbers? Our additions are
   the memory clock (they fix it), embedded hardware (they use an A6000), the delay curve, and the
   switching cost.
2. **Is a measured-positive-plus-measured-negative paper (Pv1) stronger than a pure measurement
   study (Pv2)?** Pv1's positives are small in absolute terms — 670 mW, −4.1% of SoC energy, ≈−0.8%
   of `E_succ`.
3. **Does the sim/hardware split survive review?** Success from LIBERO on a Mac, watts from the
   Jetsons, actuator energy from MuJoCo torques under a datasheet servo model whose quiescent
   constant is 58% of the arm number.
4. **Is the quantisation-slack observation actually novel**, or is it folk knowledge in the
   real-time-systems literature that we should be citing rather than claiming? It follows in one line
   from `d = ⌈L/Δt⌉`, which is suspicious.
5. **Should the arm half be dropped entirely** until the INA260 exists? H4's robust result (1.40×) is
   compute-only; the arm numbers only strengthen a conclusion that already holds without them, while
   importing a 58%-guess constant.

---

## Dropped sections

None.

---

## Addendum 1 (2026-12-02, evening) — four results, one retraction, and a re-read of ActTune

### 1.1 ActTune is a quantisation paper. Our earlier characterisation was wrong.

The 12-01 literature audit treated ActTune (arXiv:2610.08444) as a per-call DVFS paper with the same
framing as ours. Reading the full text, that is not what it is. It is
*"ActTune: Action-Aware Precision and GPU Operating-Point Adaptation"* (Zou Qingyun et al., NUS,
submitted 6 Oct 2026), and its **primary knob is per-layer precision** — W4A16 / W4A8 / W4A4, chosen
before each policy call by a 3-leaf decision tree over 13 motion and gripper features plus
proprioception. GPU frequency and power cap are a **secondary** knob applied from an offline lookup
table. The 76.8% headline is mostly quantisation plus custom INT4×INT4 Tensor Core kernels.

**The number that matters to us: their operating-point ablation (400 episodes) beats the best FIXED
operating point by 4.15 points.** That is the apples-to-apples figure for "does per-call power
switching beat static tuning", and it is small — consistent with our own 1.0% decoupling gap, and
explained by §1.4 below.

What this re-read **confirms** as unclaimed:

- **The memory clock.** Verbatim, §3.4: *"Comparisons use the same memory frequency."* Reference is
  1800 MHz on an RTX A6000. Memory DVFS is never studied, and is not listed as a limitation.
- **Embedded hardware.** The A6000 is the only GPU. No Jetson, no edge device, despite the paper
  motivating from battery-powered robots.
- **A success-vs-delay curve.** None. Their latency constraint is an assumed **+10% budget**.
- **Switching cost.** They say switching overhead is "included" but never quantify it, and they gate
  operating-point changes to **≥2 inference requests apart** on hardware that settles far faster
  than Orin — an unquantified admission that the cost is real.
- **Artifacts.** No code, no weight banks, no decision tree, no lookup tables. GitHub search returns
  zero. The base checkpoints are public (`moojink/openvla-7b-oft-finetuned-libero-*`, MIT, 8B BF16;
  `gs://openpi-assets/checkpoints/pi05_libero`, licence unstated), so their **models** are reusable
  and their **method** is not.

Their only stated limitation is *"Validation on physical robots remains future work."*

### 1.2 NEW (E1): ActTune's +10% latency budget is the wrong SHAPE, and we can price it

`analysis/acttune_budget.py`, against the measured state table and the n=50 delay curve.

A percentage budget cannot see a quantisation boundary. Applying ActTune's own rule to our 24
measured AGX states:

- **13 of 24 states cross a delay-step boundary inside the +10% budget.** Worst case
  `MODE_50W_gpu816 native` at 195.8 ms has **4.2 ms** of free latency, so spending the 19.6 ms the
  budget allows moves d=4→5, success 74%→62%, **`E_succ` 366→513 J (+40.0%)**. Their configurations
  land at +7.79–8.63%, so this is inside what they report, not a worst case we invented.
- In the other direction, across the 11 non-crossing states there is a mean **37.2 ms of free
  latency against a 16.3 mW budget — 2.28× more room than their rule permits them to use.** Expected
  free room is Δt/2 = 25.0 ms, independent of the state.

**So the budget is simultaneously too loose and too strict.** This is the strongest novel claim the
project has, it is a direct critique of a published method, and it cost no board time.

The replacement is a **design rule, not a controller** — our own data says controllers add ~1% over
good static tuning, so "free-slack scheduler" was overselling it:

> Spend latency up to the quantisation boundary. Never past it. A percentage latency budget is the
> wrong shape for a chunked async controller.

### 1.3 NEW (E2): the memory cap is worth 71% more at float16 than at float32

`bench/emc_precision_grid.sh` → `results/emc_precision.csv`, graded by `analysis/e2_grade.py`.
16 cells, 22 s steady-state busy windows, uncapped bracketed first and last. **G-c drift control
passed everywhere** (max 272.8 mW against a 300 mW gate).

| clock | precision | capping EMC to 2133 saves |
|---|---|---|
| gpu1300 | float32 | −3076 mW (−6.1%) |
| gpu1300 | float16 | **−5269 mW (−13.7%)** |
| gpu408 | float32 | −939 mW (−5.5%) |
| gpu408 | float16 | **−1259 mW (−7.4%)** |

**These supersede the 670 mW figure, which was idle-only and which this confirms was a lower bound —
by a factor of 8 at gpu1300/float16.**

**G-a PASSES on magnitude**: at the saturating cap the saving is **+71% larger at float16** at
gpu1300 and **+34%** at gpu408. The cap's *value* depends on precision. Since ActTune's primary knob
*is* precision and it holds the memory clock fixed, it would collect the smaller number by
construction. That is the extension, stated as a magnitude claim.

**RETRACTION, same day.** The in-script verdict printed *"ARGMIN MOVES — the optimal memory clock
depends on precision."* **That is wrong.** Both precisions saturate by 2133 MHz and 1066 is within
the replicate floor of it (36 mW and 136 mW apart). The argmin did not move; the script failed to
compare its margin against the floor, which is the exact discipline rule the repo already carries.
`analysis/e2_grade.py` catches it. **Claim magnitude, never argmin.**

**G-b disqualified one cell, and it is E1 happening in a live measurement.** `gpu408 float16` sat at
L_est = 149.7 ms, **0.3 ms** under the 150 ms boundary. The cap added 1.8 ms and pushed d from 3 to
4. A 7.4% power saving destroyed by crossing a boundary it had 0.3 ms of room on.

**Incidental and possibly larger than the experiment's own result: the float16 prefix is ~3.9×
faster than float32.** L_est 204.8→52.7 ms at gpu1300, 621.8→149.7 ms at gpu408 — far more than the
2× byte reduction explains, so float32 is probably not reaching tensor cores. `gpu1300 + float16 +
emc2133` gives 60.8 ms, **d=2 at 20 Hz and d=2 at 30 Hz**, rough `E_succ` ≈ 340 J against the
current best 355 J. **Caveat: prefix-only, and there is no accuracy check on an fp16 prefix** — MPS
aborts on mixed-dtype matmul, so B6 blocks the one measurement that would make this quotable.

### 1.4 NEW: the second task passes every gate and exposes the headline

`sim/run_second_task.sh` → `sim/results/second_task.csv`, n=50/cell, seed 3000, same checkpoint.

| delay | `libero_spatial[0]` | `libero_object[0]` |
|---|---|---|
| d=2 | 38/50 (76%) | **50/50 (100%)** |
| d=4 | 37/50 (74%) | **50/50 (100%)** |
| d=8 | 26/50 (52%) | 47/50 (94%) |
| d=12 | 11/50 (22%) | 13/50 (26%) |

All three pre-stated gates passed: flat knee (paired p=1.0), collapse by d=12 (p=0.0000), usable
level. **The SHAPE of the curve transports — flat, then a cliff.**

**But the level and the knee position both move.** On `libero_object` the knee is at **d=8, not
d=4**, and at 100% success there is essentially nothing for power tuning to win: the 41% misranking
falls to roughly **0%** on that task.

**This is the regime law, measured rather than asserted.** `E_succ = E_attempt / p`, so the
misranking is amplified by `1/p` and is inert near p=1. Two tasks, same policy, same hardware, and
the magnitude tracks how far below 100% the task sits. It also explains ActTune's 4.15 points
directly: their policies run at 97–98%.

| regime | success drop | `E_succ` penalty |
|---|---|---|
| ActTune, OpenVLA-OFT | 97.0% → 95.5% | 1.6% |
| ActTune, π0.5 | 98.4% → 95.5% | 3.0% |
| ours, `libero_object[0]` | 100% → 94% | ~0% |
| ours, `libero_spatial[0]` | 74% → 62% | **19.4%** |

**And it is a genuine problem for the headline.** The 41% rests on `libero_spatial[0]`, now visibly
the harder of the two tasks measured. A reviewer will say we chose the task where the effect exists,
and on present evidence they are right.

**B3 is therefore upgraded from "one task" to a specific, answerable question**: what is the
distribution of success rates across LIBERO tasks, and what fraction sit in the regime where the
misranking bites? That is a sweep of all 10 `libero_spatial` tasks at d=4 and d=8, n=20 each, ~2 h
of sim, and **it should run before anything else.** The claim then becomes "here is the law, and here
is the fraction of tasks it applies to", which is defensible where "41% on task 0" is not.

### 1.5 Plan changes

- **Step 8 (INA260 rig) is DELETED.** The physical rig is not coming back, so G6 never clears, the
  arm stays modelled, and **B4 is a permanent declared limitation rather than a to-do.** The arm
  model is retained deliberately (user decision, 2026-12-02); H4's robust 1.40× holds compute-only.
- **New step 0, desk-blocking: the task-distribution sweep in §1.4.** Nothing else should be written
  up before it, because it sets whether the headline is a law or a task-selection artifact.
- **New: `T_a` sweep** (`sim/run_chunk_sweep.sh`, gates pre-stated). T_a ∈ {2,5,10,20,50} at d=4,
  n=50. It is the only knob that moves the idle/busy split (idle is 49% of chunk energy), its
  staleness term `(T_a−1)/2` is **larger than d itself** at d=4 and was never priced, and it is free
  to switch. Its G-c tests whether mean staleness `d + (T_a−1)/2` is a sufficient statistic, i.e.
  whether the 2-D accuracy surface collapses to one parameter. Running at the time of writing.
- **Prefix caching is dropped** as a candidate — a well-studied trick, and dressing it up would be
  weaker than the knobs we have.
- **New candidate: the embedded feasibility wall.** Run OpenVLA-OFT (public, MIT, 8B, fits in 64 GB)
  on the AGX, measure forward-pass latency, convert to d, read success off our curve. Needs no
  lerobot and no async engine. If the prediction holds it measures the claim that the models
  achieving 97% cannot run on embedded hardware at usable staleness — which is the motivation for
  the whole low-success regime, and the justification for §1.4's answer whatever it is.


### 1.6 CORRECTION to §1.4 — the mechanism is delay tolerance, not a `1/p` amplifier

§1.4 asserted that the misranking "is amplified by `1/p` and is inert near p=1", and tabulated
ActTune's success drops as evidence. **Both halves are withdrawn.**

`E_succ = (E_ok − E_fail) + E_fail/p` = `−380 + 545/p` at our magnitudes. The relative cost of losing
one point of success is **U-shaped with a minimum near p=0.70**, not monotone: 3.34% at p=1.00,
3.12% at 0.94, **2.83% at 0.74**, 3.13% at 0.50, 4.89% at 0.26. Losing a point at 74% is marginally
*cheaper* than at 100%. There is no `1/p` amplifier in percentage terms.

What separates the two tasks is the **slope** of the success curve:

| task | success lost per tick of delay | `E_succ` cost per tick |
|---|---|---|
| `spatial[0]`, d=4→5 | −12 points | **+40.0%** |
| `object[0]`, d=4→8 | −1.5 points | **+5.3%** |

8× in slope → 7.5× in energy penalty. **Delay tolerance is the load-bearing task property; the
success level is almost incidental.** This is the stronger framing: not "the effect needs hard tasks"
but "the value of power tuning is set by a task property we can measure, and it varies 8×".

Also withdrawn: the claim that ActTune's 4.15-point gain is explained by their success level. Their
success drops are across precisions, not power states. The supportable statement is that **they
report no success-vs-delay curve, so their delay tolerance is unknown** — a gap, not a claim about
their numbers.

**Consequence for the step-0 sweep:** it must measure *slope*, so two delays per task (d=4 and d=8)
are required, not one. The design already does this; the rationale is now explicit.
