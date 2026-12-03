# Checkpoint review — LoopWatt — 2026-12-01

Scope: the hardware/CPU knob session of 2026-12-01 — the per-rail split, the steady-state power
retraction, the CPU knob verdict, the Nano's shared-rail limit — audited against the proposal's
H1–H4, plus a literature audit of whether the surviving claims are still notable.

Previous: [`checkpoint_2026-11-30.md`](checkpoint_2026-11-30.md) (and its four addenda, which this
review supersedes where they disagree), [`checkpoint_2026-11-18.md`](checkpoint_2026-11-18.md).

---

## Executive summary

LoopWatt set out to build a runtime controller that picks denoising steps **K**, execution horizon
**T_a** and power state **S** per action chunk, minimising energy per successful task. This session
measured the hardware side properly for the first time and the result is a reordering, not a win.

**Three things did not survive the audit.** (1) The power table every energy number rested on was
measured over **1.5–3 s windows** and understates busy power by **1.82× at a fast clock but only
1.16× at a slow one** — a non-uniform bias toward exactly the state it recommended. Re-measured on
25 s windows, the recommended operating point moves from **d=2 to d=4**, and yesterday's
`MAXN_gpu1300_emccap2133` recommendation is withdrawn. (2) "The CPU rail is 3.4%, so CPU knobs
cannot pay" reached the right conclusion by the wrong route: the rail is **17.1 W capable**, and the
workload uses 11% of it. (3) Most seriously, **H4's headline 41% misranking depends on a success
difference that is not statistically resolved** — d=4 vs d=5 is `p=0.070` on a paired exact McNemar
over 50 shared initial states.

**And the literature audit is the bigger finding.** [ActTune](https://arxiv.org/abs/2610.08444)
(Oct 2026) defines energy per success as *"total episode GPU energy, including failures and gaps
between calls, divided by successes"* — LoopWatt's metric, verbatim — adapts GPU frequency and power
cap **per inference call**, evaluates on **LIBERO**, and reports up to **76.8%** energy-per-success
reduction. The project's original framing is largely scooped. What remains unclaimed is narrower and
mostly negative: ActTune runs on an RTX A6000 with the **memory clock held fixed**, measures **no
actuator energy**, and reports **no success-versus-delay curve and no switching cost**. LoopWatt has
measurements in all four of those gaps.

**Verdict: stop trying to build the controller and write the embedded-transferability study.** The
honest paper is "here is why per-chunk power-state adaptation, which works on a workstation GPU,
cannot pay on a Jetson" — a claim ActTune itself cannot make and whose three load-bearing numbers we
already own.

---

## What we set out to prove

From `CLAUDE.md`, which carries the proposal's numbering
(`../LoopWatt-documentation/proposal/proposal.tex`):

> - **H1 (coupling).** The energy-optimal power state changes with K and T_a, and the optimal
>   (K, T_a, S) differs across phases, so independent tuning misses savings.
> - **H2 (savings).** LoopWatt has lower `E_succ` than baselines 0 (best static) and 4 (decoupled).
>   Falsified if the 95% bootstrap interval on the difference includes zero.
> - **H3 (no cost to success).** Success rate within a margin δ of Static-Max, δ fixed from pilot
>   data.
> - **H4 (actuator energy matters).** A meaningful share of savings comes from fewer or shorter
>   attempts, so SoC-only accounting misranks configurations.

And the project's one-line thesis, same file:

> A runtime controller picks, once per action chunk, a diffusion policy's denoising steps **K**,
> execution horizon **T_a**, and the device's power state **S**, from the current task phase and the
> remaining timing slack.

---

## Where each hypothesis now stands

| | status | evidence |
|---|---|---|
| **H1 (coupling)** | **Mechanism real, magnitude too small — twice, in two different metrics** | In watts: `E_decoupled − E_joint` = 0.080 W (1.0%) AGX, 0.138 W (2.6%) Nano. Re-asked in `E_succ`: the optimum does move with K (4 distinct argmins across K ∈ {1,2,4,10}) but the spread is 355–380 J, **~7%**, and K=1 dominates outright. Same verdict P1's G1b reached. |
| **H2 (savings)** | **Not testable as posed, and the controller it refers to is now ruled out** | Per-phase switching is arithmetically impossible: `t_stable` 1359 ms (mode) / 441 ms (clock) against phases of 230–250 ms, n=40. There is no runtime controller left to compare against a static baseline. |
| **H3 (no cost to success)** | **Inverted — this is now the binding constraint, not a side condition** | Success falls from 76% (d≤4) to 4% (d=14), n=50/point, paired. δ is not a margin to respect; it is the dominant term in `E_succ`. |
| **H4 (actuator energy matters)** | **Supported in mechanism, headline number unresolved** | Mechanism measured: a *successful* episode costs the same at any delay (78.2 steps/127.3 J at d=0 vs 80.7/124.7 at d=10); a failure costs 285 steps and ~400 J. Delay does not make attempts expensive, it makes more of them fail. But the 41% misranking rests on d=4 vs d=5 at **p=0.070** (see B1). |

**The thesis sentence itself is now falsified in two places**: it says "once per action chunk" and
"from the current task phase", and both are ruled out by the switching arithmetic.

---

## What holds up

### The async time base: the largest effect in the project, and free

**Metric.** Success rate on `libero_spatial[0]`, 20 initial states, seed 2000. Compares a *naive*
async time base (execute chunk index 0 of a chunk computed from a d-step-old observation) against an
*aligned* one (execute index d). The two arms differ in the **chunk index only** —
`sim/verify_zeros.py` shows `ZEROS` guidance is bit-exact against plain sampling at K=1 (max abs
diff 0.000e+00 over 20 frozen observations), so there is no extra compute, no guidance and no
retrain. In feelable units: at the Orin Nano's measured operating point, the fix is the difference
between a policy that never completes the task and one that completes half the time. What it
structurally cannot see: anything about *why* a stale action fails, and anything outside this one
task and one suite.

| cell | success | 95% Wilson | `E_act`/success |
|---|---|---|---|
| sync, d=0 (ceiling) | 15/20 | [53.1%, 88.8%] | 257 J |
| naive, d=10 | **0/20** | [0.0%, 16.1%] | **∞** |
| aligned, d=10 | **10/20** | [29.9%, 70.1%] | **543 J** |

Paired exact McNemar, 10 discordant pairs all one way, **p=0.0020**. Pre-stated gates (B ≤ 2/20,
C ≥ 9/20, p < 0.05) all passed. The naive arm burns **8677 J of actuator energy across 20 episodes
and produces nothing.**

Honest framing, which earlier write-ups got wrong: alignment recovers 10 of the 15 successes the
delay cost — **two thirds of the way back to the no-delay ceiling, not all of it.** Accuracy at d=10
is still 25 points below sync. The claim is "alignment converts a cliff at ~100 ms into a slope out
to ~450 ms", not "500 ms is free".

### The success-versus-delay curve, recomputed from raw data

**Metric.** Success rate against async delay `d` in control steps (Δt = 50 ms at LIBERO's 20 Hz),
aligned time base, K=1, T_a=10. **Recomputed from `origin/mikul/hw-sim`** —
`sim/results/hw_sweep.csv` and `sim/results/boundary_sweep.csv`, 200 rows each — not inherited from
the branch's summary. All 8 points reproduce exactly. Crucially, **all eight cells use the same 50
initial states**, so the comparisons are paired and McNemar applies.

| d | 2 | 3 | 4 | 5 | 8 | 10 | 12 | 14 |
|---|---|---|---|---|---|---|---|---|
| success /50 | 38 | 37 | 37 | 31 | 26 | 22 | 11 | 2 |
| rate | 76% | 74% | 74% | 62% | 52% | 44% | 22% | 4% |
| 95% Wilson | [63,86] | [60,84] | [60,84] | [48,74] | [38,65] | [31,58] | [13,35] | [1,14] |

Paired exact McNemar on the decision-relevant pairs:

| comparison | discordant | p | |
|---|---|---|---|
| d=2 vs d=3 | 4 – 3 | 1.0000 | flat |
| d=2 vs d=4 | 3 – 2 | 1.0000 | flat |
| **d=4 vs d=5** | **7 – 1** | **0.0703** | **not resolved** |
| d=4 vs d=8 | 13 – 2 | 0.0074 | resolved |
| d=4 vs d=10 | 15 – 0 | 0.0001 | resolved |
| d=10 vs d=12 | 12 – 1 | 0.0034 | resolved |

**What is resolved:** the curve is genuinely flat from d=2 to d=4 (p=1.0 both links), and d=4 beats
everything from d=8 out (p ≤ 0.0074). **What is not:** the knee's exact location, d=4 versus d=5, at
p=0.070 with 7–1 discordant. Unpaired, separating 74% from 62% needs n≈118/arm for 80% power; at
n=50 the unpaired power is ~25%. Pairing does much better — 7–1 at n=50 — and **n≈100 would settle
it.**

### The per-rail power decomposition (new, and it closes a whole knob family)

**Metric.** Instantaneous rail power from the carrier board's two INA3221 current monitors, read via
`tegrastats`, averaged over a 20 s idle window and the **tail** of a ~50 s load (tail-anchored so a
model-load warmup at the head is excluded). `bench/rail_split.py`, read-only — no clock, mode or EMC
write, so it is safe on the borrowed AGX and needs no sudo. Units to feel: the AGX idles at ~7 W and
runs SmolVLA's prefix at ~50 W. What it structurally cannot see: absolute truth — these are
uncalibrated shunts, G6 never cleared, so they are a consistent **relative** scale. The argument
below is entirely about ratios between rails measured at the same instant, which is the quantity
least sensitive to calibration error.

| rail | what is on it | idle | sd | % idle | busy (prefix) | delta |
|---|---|---|---|---|---|---|
| `VIN_SYS_5V0` | carrier board, USB, Ethernet, display, fan | 4126 mW | 40.5 | **58.6%** | 7898 | +3772 |
| `VDD_GPU_SOC` | GPU + SoC fabric, memory controller | 2668 mW | 0.4 | 37.9% | **40900** | **+38232** |
| `VDDQ_VDD2_1V8AO` | DRAM I/O + DRAM core + 1.8 V always-on | 400 mW | 0.0 | 5.7% | 2671 | +2271 |
| `VDD_CPU_CV` | 12 Cortex-A78AE cores **+ DLA + PVA** | 242 mW | 0.0 | **3.4%** | 1814 | +1572 |

### The CPU knob verdict, with the mechanism corrected

| AGX `VDD_CPU_CV` | |
|---|---|
| full pipeline (real policy, preprocessing included) | 1893 mW |
| prefix only | 1814 mW |
| idle | 242–250 mW |
| **full tilt, 11 of 12 cores spinning** | **17137 mW** (sd 108.8, n=39) |

1. **Preprocessing is not the CPU cost.** Full pipeline 1893 mW vs prefix-only 1814 mW: resize,
   normalise, pad, tokenise and postprocess together are about **4%** of CPU draw. This retro-
   explains an experiment already run — **reducing camera resolution was cutting the 4%, not the
   96%.** It could not have paid in power even if accuracy had held, and accuracy did not hold.
2. **The rail is not small; the workload's use of it is.** 17.1 W of capability, 1.8 W used during
   inference — about **11%**. The CPU spends the chunk *waiting on the GPU*. Under the CPU-only load
   `VIN_SYS_5V0` moved +107 mW and `VDD_GPU_SOC` +183 mW, confirming the rails are well separated
   and the load landed where intended.
3. **C7/CC7 power gating already works, and the number proves it.** Idle 250 mW against 17.1 W
   capability is **1.5%**. Forcing power gating would switch off what the kernel already switched
   off.

Ceiling, propagated: the CPU rail is 0.272 J of a 7.71 J chunk (**3.5%**); the SoC is ~28% of a
successful attempt; so the entire rail is **~1.0% of `E_succ`** — if deleted outright, which is
impossible. Against that, one extra step of delay costs 5.8%. **The downside of a CPU knob exceeds
its entire upside by ~6×.** CPU clock, governor, cores-online and power gating are all closed.

**The one CPU-side knob that survives** is whether the GPU wait *spins*. If the loop busy-waits on
CUDA synchronisation instead of sleeping, the CPU burns power doing nothing for the whole wait, and
fixing it costs zero latency. Untested.

### The Nano's shared rail — a hard instrument limit

The Orin Nano exposes `VDD_IN` (whole module), `VDD_SOC`, and **`VDD_CPU_GPU_CV` — one rail carrying
both CPU and GPU.** No instrument on that board can separate CPU from GPU power. This is a limit to
state in the paper, not a gap to fill.

Bounded with a CPU-only load (no GPU, no torch), `results/rail_split_nano.csv`:

| | idle | busy, 5 of 6 cores | delta |
|---|---|---|---|
| `VDD_IN` | 4586 mW (sd 7.3) | 9072 mW (sd 19.2) | +4486 |
| `VDD_CPU_GPU_CV` | 522 mW (sd 13.8) | 4928 mW | **+4406** |
| `VDD_SOC` | 1475 mW | 1464 mW | −11 (noise) |

A 6-core run gave +5190 mW; 4406/5190 = 0.85 against an expected 5/6 = 0.83, so the measurement is
linear in core count. **The 6-core row is discarded**: every busy rail reported `sd = 0.0` over n=40
because six spinning cores starved the sampler thread. Per core: Nano 881 mW, AGX 1535 mW.

**The one real board difference, measured.** Nano CPU idle is 522 of 4586 mW = **11.4% of module
idle**, against the AGX's 250 of 7047 = **3.5%** — idle CPU power is **3.3× more significant on the
Nano.** That is the strongest case anywhere for a CPU knob, and it is still a case for ~1–3%.

**And latency is far more precious there, which cuts the other way.** The Nano sits at d=10 on the
steep part of the curve: d=10 is 44%, d=12 is 22%, so **100 ms costs half the successes** against
5.8% near the AGX's knee. A CPU knob that slows the loop is *more* dangerous on the Nano, even though
its rail is relatively bigger.

---

## What did not survive the audit

### Retraction 1: the power table, and with it the recommended operating point

`analysis/smolvla_feasibility.py` ran with `--iters 15 --warmup 3`. At ~100 ms per iteration that is
a **1.5 s** busy window — which its own `window_s` column recorded all along.

| state | L | busy, 15 iters | busy, 25 s | ratio |
|---|---|---|---|---|
| `MAXN_gpu1300` | 98.7 ms | 27680 mW | **50467 mW** | **1.82×** |
| `MAXN_gpu612` | 140.1 ms | 16628 mW | 21577 mW | 1.30× |
| `MAXN_gpu408` | 178.2 ms | 14319 mW | 17192 mW | 1.20× |
| `MODE_50W_gpu408` | 184.4 ms | 13932 mW | 16139 mW | 1.16× |

**The error is not uniform.** A short window catches proportionally more devfreq ramp at a high
clock. The old table therefore understated *fast* states most, biasing the frontier toward exactly
the state it picked. Steady-state busy power spans **16.1–50.5 W, a 3.1× range.** Recomputed:

| state | L | d | success | busy W | E/chunk | `E_succ` |
|---|---|---|---|---|---|---|
| `MAXN_gpu1300` | 98.7 ms | 2 | 76% | 50.47 | 7.818 J | 385 J |
| `MAXN_gpu612` | 140.1 ms | 3 | 74% | 21.58 | 5.637 J | 368 J |
| `MAXN_gpu408` | 178.2 ms | 4 | 74% | 17.19 | 5.357 J | 363 J |
| **`MODE_50W_gpu408`** | 184.4 ms | **4** | 74% | 16.14 | **5.204 J** | **360 J** |

Addendum 2's sensitivity analysis predicted this at a ~1.8× rescale; the measured factor is 1.82×.
**The sensitivity check earned its keep.** Note what drives the new choice: at d=2 vs d=4 success is
statistically indistinguishable (p=1.0 paired), while busy power differs 3.1× and *is* resolved. So
preferring d=4 rests on the resolved quantity, which is the right way round.

### Retraction 2: "the GPU clock plateau is flat" — scoped, not deleted

P1 measured 306→408 MHz as 0.011 ± 0.011 W. That was **average** power over a ~6%-duty
diffusion-policy chunk, where the board is idle almost always and the average is flat by
construction. **Instantaneous busy power is strongly clock-dependent (3.1×); chunk-average power at
low duty is not.** Which matters is decided by duty cycle, and SmolVLA at the operating point runs
19% duty. Both measurements are correct; the generalisation from one to the other was not.

### Retraction 3: the reason given for the CPU verdict

"The CPU rail is 3.4%, so CPU knobs cannot pay" — conclusion stands, reason was wrong. See above.

### Minor data hygiene

- Four `rail_split.csv` rows carry tag `0_gpu306` from the fallback tag path, taken in MAXN with the
  GPU unpinned (idling at 306 MHz, ramping to 1300 under load). A tag reading as a pinned 306 MHz
  state is the mislabelling class that produced 108 useless EMC cells in P1. **Relabel
  `MAXN_unpinned`.**
- `bench/emc_probe.sh` probed bpmp debugfs and CCF nodes and never worked. The mechanism that *does*
  work is `/sys/kernel/nvpmodel_clk_cap/emc`, used successfully by `~/lw_vla_sweep.sh` — which is
  what produced the `emccap2133` / `emccap665` rows. **This answers the standing open question "why
  did the overnight EMC cap never apply": it was written to the wrong node.** `emc_probe.sh` should
  be deleted rather than fixed.
- A repo-wide lock bug fixed: all three shell callers used `exec 9>"$LOCK"`, which fails for **root**
  with `EACCES` when the lock file belongs to another user, because `fs.protected_regular` refuses an
  `O_CREAT` open of another user's file in a sticky world-writable directory and root is not exempt.
  `flock -n 9` on an fd that never opened then returns non-zero exactly like a held lock, so the
  script blamed a phantom process. Now in `bench/gpu_lock.sh`, opening read-only.

---

## Literature audit: is any of this still notable?

### The original framing is largely scooped

**[ActTune, arXiv 2610.08444](https://arxiv.org/abs/2610.08444)** — *Action-Aware Precision and GPU
Operating-Point Adaptation for Energy-Efficient Vision-Language-Action Inference*:

- Defines *"Energy per success is total episode GPU energy, including failures and gaps between
  calls, divided by successes."* **That is LoopWatt's `E_succ`, including the failure-charging that
  the project treats as its distinguishing insight.**
- Defines *"a GPU operating point as a requested frequency–power-cap pair"* and adapts it **per
  inference call** from a frozen lookup table: *"After each inference, the controller predicts the
  next decision region and precision configuration."*
- Evaluates on **LIBERO** (all four suites, 10 tasks × 50 initial states), with OpenVLA-OFT and π0.5.
- Reports *"reduces energy per successful task by up to 76.8%"* and *"improves mean task success by
  up to 2.3% relative to state of the art."*

This is, to a first approximation, the controller LoopWatt proposed — built, working, and published,
with the same metric on the same benchmark.

**Also relevant:**
- **[SkipVLA, arXiv 2609.20648](https://arxiv.org/abs/2609.20648)** measures *"total energy
  consumption per trial on the NVIDIA Jetson Thor"*, on LIBERO, **with SmolVLA among its policies**.
  It reports 52.4% / 29.1% per-trial energy reduction. It computes statistics *"over successful
  trials only"* — i.e. it does **not** charge failures, which is the weaker accounting.
- **[RTC, arXiv 2506.07339](https://arxiv.org/abs/2506.07339)** already specifies the asynchronous
  schedule in terms of inference delay d, requiring inference to start at `s − d`. **So index
  alignment is not our discovery** — it is the correct implementation of a published method. Our
  contribution there is the *measurement of what getting it wrong costs*, which is a finding about
  evaluation harnesses, not a method.
- **[A2C2, arXiv 2509.23224](https://arxiv.org/abs/2509.23224)** uses a positional feature encoding
  the action's index within the chunk, and reports being orthogonal to RTC.
- **[FASTER, arXiv 2603.19199](https://arxiv.org/abs/2603.19199)** argues prior work neglects
  reaction latency and targets Time-to-First-Action; it reframes the latency question but we found
  no success-versus-delay curve in it.

### What is still unclaimed, and it is all in ActTune's blind spots

| gap | ActTune | SkipVLA | LoopWatt has |
|---|---|---|---|
| **Embedded hardware** | RTX A6000 workstation GPU | Jetson Thor (compute only) | AGX Orin + Orin Nano, per-rail |
| **Memory clock** | *"Comparisons use the same memory frequency"* — held **fixed** | not studied | EMC cap measured; 2133 free at max GPU clock, 665 costs +48% latency |
| **Actuator energy** | **none** — *"does not isolate inference energy or measure whole-robot energy"* | none | simulated from MuJoCo torques, per phase |
| **Success vs inference delay** | none found | none found | n=50/point, paired, 8 delays, McNemar |
| **Power-state switching cost** | *"measurements include switching overhead"* but no latency reported | none | `t_stable` 1359 ms mode / 441 ms clock, n=40 |
| **Measurement-window validity** | *"four matched episodes and one measurement per setting... design evidence rather than a precise estimate"* | — | the 1.82× vs 1.16× non-uniform bias, quantified |

**The notable claim that survives is a transferability critique, and it is sharp.** ActTune switches
GPU operating points *between every inference call* on a workstation GPU. On a Jetson we measured
clock-switch stabilisation at **441 ms** against a **500 ms** chunk period — so the knob ActTune
relies on has, on embedded hardware, a settling time comparable to the entire decision interval.
That is a specific, measured, citable reason a published method does not transfer to the deployment
target the method is motivated by. Neither ActTune nor SkipVLA can make or refute that claim.

**Marked as inference, not measurement:** that ActTune would actually fail on a Jetson. We have the
switching latency and the chunk period; we have **not** run ActTune or any per-call switching
controller on a Jetson and measured its `E_succ`. Named alternatives: ActTune's asynchronous
between-call application might hide the settling cost; its power-cap knob may settle faster than the
devfreq clock we measured; a longer T_a would widen the decision interval past 441 ms. **The one
experiment that separates them is P1 below.**

---

## What is blocking the result

**B1 — The headline's load-bearing comparison is at p=0.070.** H4's 41% misranking requires that
watts-tuning picks `MAXN_gpu306` (d=5, 62%) while `E_succ`-tuning picks d=4 (74%). Paired McNemar on
d=4 vs d=5 is 7–1 discordant, **p=0.0703**. Everything else about the curve is resolved; this one
link is not, and it is the one the headline needs.

**B2 — `MAXN_gpu306` has no steady-state power measurement.** Its `E_succ` (~509 J, the +41%) comes
from scaling the short-window figure by 1.15×, not from measuring it. Given retraction 1, an
inherited scaling factor is exactly the thing not to trust.

**B3 — One task, one suite.** Every success number is `libero_spatial[0]`. The curve's *shape* is the
input to every energy conclusion, and it has n=1 task.

**B4 — Actuator energy is uncalibrated.** `PANDA_NOMINAL` is datasheet-shaped, not fitted; its 18.0 W
quiescent constant is a guess accounting for roughly half of per-episode arm energy. The ranking is
robust to it (successes and failures differ 3.6× in duration) but no absolute joule is quotable, and
the arm/SoC ratio of 4.1:1 is the main result's load-bearing number. **No INA260 rig exists** — G6
never cleared.

**B5 — SoC power is n=1 per cell.** The 3.1× clock range is far beyond noise; the 360-vs-385 J
ordering is 7% and has no replicates.

**B6 — fp16 is unverifiable in our environments.** Latency is measured (185.7 → 48.2 ms, d=4 → d=1)
but accuracy is not: MPS aborts the process at the Metal driver on mixed-dtype matmul, and no AGX
environment has both CUDA torch and lerobot (JetPack's GPU wheel is Python 3.10, lerobot needs 3.12).
The same wall blocks SmolVLA on the Nano entirely — that board has **no torch in any environment**,
and it is a teammate's machine with a second user's home on it.

---

## What we plan to do, in order

Desk work and cheap measurements first. Costs are wall-clock for one person.

**1. Settle B1. Extend the delay curve to n=100 at d=4 and d=5 only.** Sim, no board.
*Gate, pre-stated:* paired exact McNemar on d=4 vs d=5 reaches p < 0.05. If the 7–1 discordant
pattern holds, n=100 gives p≈0.002. **Cost: ~2 h.** *If it fails to resolve, H4's 41% is withdrawn
and the paper's headline becomes the delay curve itself.*

**2. Settle B2. Measure `MAXN_gpu306` on a 25 s steady-state window.** Needs the AGX and sudo.
*Gate:* busy power within 1.25× of the short-window figure (consistent with the 1.16–1.20× seen at
slow states). A larger ratio means the ramp bias extends further down the clock range than modelled
and every state needs re-measuring. **Cost: ~5 min of board time.**

**3. Replicate the four re-measured states ×3 (B5).** *Gate:* within-cell sd of busy power under
0.5 W, and the 360-vs-385 J ordering preserved in all three replicates. **Cost: ~30 min board time.**

**4. Second LIBERO suite, n=50, d ∈ {2, 4, 8, 12} (B3).** `libero_object` or `libero_goal`.
*Gate:* flat region extends to d=4 ± 1 and collapse by d=12, i.e. the same shape. A different knee
location means the exchange rate is task-specific and must be stated per task. **Cost: ~6 h sim.**

**5. The sleep-vs-spin check.** Instrument whether the GPU wait busy-waits. *Gate:* if `VDD_CPU_CV`
during the GPU wait exceeds idle by more than 200 mW, there is a latency-free saving; otherwise the
CPU family is closed completely. **Cost: ~2 h.**

**6. The EMC knee at 1600/1331/1066**, via `/sys/kernel/nvpmodel_clk_cap/emc`. *Gate:* a cap counts
as applied only if peak live rate under load stops at the target (idle EMC sits at minimum whatever
the cap, so idle readback proves nothing). Then: find the highest cap whose latency cost is under
one delay step (50 ms). **Cost: an afternoon.**

**7. The INA260 rig (B4).** The only route to a quotable actuator number. **Cost: hardware + ~1 day.**

Dropped from earlier lists, with reasons: the per-phase controller (switching arithmetic), the
custom insertion task (engineering the task to fit the method), further algorithmic knob screens
(all closed at d=0), RTC guidance (5 cells at d=14/20, all 0/10), `bench/emc_probe.sh` (wrong node),
and the equalised-exposure refinement (does not change a decision).

---

## If those fail

- **If step 1 does not resolve d=4 vs d=5**, H4's 41% is withdrawn and the contribution becomes the
  **delay curve plus the embedded transferability critique** — still unclaimed, but the paper loses
  its quantitative headline and becomes primarily a measurement study.
- **If step 2 shows `MAXN_gpu306` far off its scaled estimate**, the ramp bias is worse than modelled
  and *every* energy number needs re-measurement before anything is published. That is a week, and it
  is the correct response.
- **If step 4's second suite has a different knee**, the exchange rate is task-specific. The paper
  then reports a *method* for finding a task's delay budget rather than a budget, which is arguably
  the better contribution and is what P1 below needs anyway.
- **If the INA260 rig does not happen**, the actuator half must be labelled simulation-only
  throughout, and the arm/SoC ratio drops from a result to a modelling assumption. H4 then rests on
  the *ranking* argument alone, which survives but is weaker.

---

## Candidate pivots

Each keeps the thesis — energy per successful task, both boards, the latency→accuracy channel — and
names the bottleneck it dodges.

**P1. The embedded transferability study of per-call power-state adaptation.** *(Strongest; this is
the paper.)* Implement the simplest version of ActTune's loop on the AGX — switch GPU clock between
inference calls from a frozen table — and measure `E_succ` against the best static state. Dodges
**B3 and B4** entirely, because it needs no new accuracy curve and no actuator calibration: the
comparison is SoC energy and success at a fixed task. Produces a direct, citable result about a
published method on the hardware that method is motivated by. We already own the switching latency,
the rail split and the static frontier. *Cost: ~1 day, mostly board time.* *Risk: it might work,
which is also a publishable answer.*

**P2. The delay budget as the object of study, not a constraint on it.** Make the deliverable "how to
find, and what sets, a VLA's usable inference-delay budget on a given board" — the n=50 paired curve
method, two suites, both boards, with the budget converted into watts via the static frontier.
Dodges **B1 and B4**: it does not need the d=4/d=5 link resolved (the resolved claims suffice) and
does not need actuator energy at all. *Cost: ~2 days sim.* *Weakness: the least novel framing, since
FASTER and RTC are circling it.*

**P3. `T_a` × power state — the one untested knob pair.** Mean staleness is `d + (T_a−1)/2`, so T_a
trades accuracy against inference rate: fewer, longer chunks mean less SoC energy per second and
staler actions within the chunk. Our best cell all session was d=5, T_a=4. This is the **first
genuine accuracy↔energy knob in the project**, both halves measurable with existing scripts, and
nobody has swept it. Dodges **B2** (it is a sim-side sweep first). *Cost: ~4 h sim per T_a, needs a
success curve per T_a.* *This is the only candidate that could still support H1 in a form worth
claiming.*

**P4. The Nano as the headline board.** Everything interesting is sharper there: d=10 forced, on the
steep part of the curve, CPU idle 3.3× more significant, and a shared CPU/GPU rail that makes an
honest point about what embedded instrumentation can and cannot resolve. Dodges nothing on its own —
it **adds** B6 (no torch on that board, and it is not ours to install on). *Cost: unknown, gated on
an environment decision that is Shawn's to make.*

**Labelled as a different project, not a pivot:** the custom insertion task. It would give phases
lasting seconds, which is the condition under which the per-phase controller could work — but
building the task so the method works is the thing to put in the paper as a *stated condition*, not
a work item.

---

## Open questions for an advisor or reviewer

1. **Does ActTune scoop us, in Prof. Wan's judgment?** Same metric, same benchmark, per-call GPU
   operating-point adaptation, published October 2026. Our answer is "the embedded transferability
   critique is the remaining contribution" — is that enough for this venue, or is the right move to
   cite it as motivation and reframe entirely around P1?
2. **Is a measured negative about a published method's transferability a sufficient contribution?**
   The three numbers are solid (switching latency, rail split, static frontier) and the conclusion is
   a non-result for the method. Does that clear the bar, and does it need the ActTune loop actually
   implemented (P1) or does the arithmetic suffice?
3. **How much does the simulation/hardware split cost us?** Success comes from LIBERO on a Mac,
   watts from the Jetsons, actuator energy from MuJoCo torques under a datasheet servo model. Each
   half is defensible; is the composition?
4. **Is H1 worth one more attempt via P3, or should it be reported as unsupported twice and dropped?**
   Measured: the mechanism exists in both metrics (4 distinct argmins in each) and the gap is ~1% in
   watts and ~7% in `E_succ`. T_a is the one knob pair never swept.
5. **Should the Nano be instrumented at all,** given its CPU and GPU share one rail? The honest
   framing is that the board cannot answer the question we would ask it — but it is the board where
   the delay constraint actually binds.

---

## Dropped sections

None. Every section of the template had content this round.

---

## Addendum, 2026-12-02: d=6,7 arrive; the plateau is real and unreachable; B1 resolved

Mikul added d=6 and d=7 at n=50 (`origin/mikul/hw-sim`). Full curve: d2-4 ~75% (38/37/37),
d5-8 ~55-60% (31/30/27/26), d10 22, d12 11, d14 2. **Flat to d=4, one step down at d=5, a shallower
decline through d=8, then the cliff after d=10.**

**The frontier's success model is validated.** `analysis/e_succ_frontier.py` interpolated linearly
between the measured d=5 and d=8 points; the new measurements land where it predicted — d=6
interpolated 58.7% against 60% measured, d=7 interpolated 55.3% against 54% measured. Every energy
number computed through that interpolation stands.

### B1 is resolved, by a test more powerful than the one it was blocked on

Mikul's paired `E_succ` computation gives 408 (d=4) = **96 J [69-136]** and 306 (d=5) =
**135 J [93-200]**, paired ratio **1.40x [1.07, 1.90]**. The interval excludes 1.0, so **the
misranking is resolved.** It agrees with this repo's independent SoC-only figure of 94.7 J for
`MAXN_gpu408` to within 2%.

Why this succeeds where the success-only McNemar (7-1 discordant, p=0.0703) did not: `E_succ` pools
the **resolved** energy difference with the **borderline** success difference, so the combined
statistic has more power than either component. The success-only test remains the more conservative
statement and should be reported alongside, not replaced — but **B1 no longer blocks the headline**,
and step 1 of the plan (n=100 at d=4/d=5) drops from "required" to "nice to have".

Note both figures are **SoC-only**; they exclude actuator energy. With the arm included the same
ratio holds but the absolute floor is far higher (266 J at d=4), and as the next section shows, the
arm makes the conclusion stronger, not weaker.

### Mikul's structural point, and why the plateau is shut

Observation: **no AGX state with SmolVLA at K=1 lands at d=6-7** — the slowest is `gpu306` at d=5.
So the d5-d8 region is precisely where a latency-spending knob (an EMC cap, core offlining) would
put you, and it is where success is flattest. That is the right question and the answer is no, for a
reason that needs no power measurement at all.

**The arm-only floor** — `E_succ` with the SoC energy set to *zero*, i.e. the cost that no power
knob can ever recover:

| d | success | `E_succ` floor at zero SoC energy |
|---|---|---|
| **4** | 74% | **266 J** |
| 5 | 62% | 370 J |
| 6 | 60% | 392 J |
| 7 | 54% | 466 J |
| 8 | 52% | 494 J |
| 10 | 44% | 634 J |

The d=4 reference (`MODE_50W_gpu408`) is **360 J**. **The floor at d=5 is already 370 J.** So a
state at d=5 or beyond loses to d=4 *even if its SoC drew no power whatsoever*. Solving for the busy
power a d=6/7/8 state would need in order to tie:

| | with arm | SoC-only |
|---|---|---|
| d=6 | impossible (needs negative energy) | impossible (needs < 7.06 W, below the measured idle floor) |
| d=7 | impossible | impossible |
| d=8 | impossible | impossible |

**Both accountings agree, and neither depends on a contested power number** — only on the success
rates and the 7.06 W idle floor. Even in Mikul's SoC-only accounting, a d=5 state would need busy
power at or under **7.64 W** against an idle floor of **7.06 W**.

**The plateau's internal flatness is irrelevant because the step to enter it is unaffordable.** The
door costs 74% → 62%, and the failures that step buys cost more than the entire SoC energy budget.

### The screening rule this gives, which replaces the old exchange-rate guidance

> **A hardware knob is worth measuring only if it costs ZERO delay steps.**

One step from d=4 raises the arm-only floor by 104 J (266 → 370), against a total SoC budget of
~48 J per successful episode. There is no power saving on this board that buys back one step of
delay. The earlier "a knob may spend ~100 ms" guidance was computed from the d=2 anchor, where
d=2 → d=4 is free *because success is flat there* (p=1.0 paired); it was never a licence to spend
into the decline, and it should be read as "stay at or under d=4", full stop.

---

## Addendum 2, 2026-12-02: Mikul's branch verified, and how our metric lines up with ActTune's

### The headline reproduces from raw episode data

Read from `origin/mikul/hw-sim` without checking it out (`git show`), because the working tree has
~30 uncommitted files. Reproducing the paired ratio from `sim/results/hw_sweep.csv` episode rows and
his own `compute_energy_j` model:

| | success | `E_succ` (compute-only) |
|---|---|---|
| `MAXN_gpu408`, d=4 | 37/50 | 96.2 J |
| `MAXN_gpu306`, d=5 | 31/50 | 134.9 J |

Paired bootstrap over the 50 shared initial states, 20 000 reps: **1.40× [1.07, 1.89]** against his
reported [1.07, 1.90]. **Confirmed.** Note his `hw_energy_join.py` computes only *per-cell* unpaired
bootstraps (`boot_esucc`); the paired ratio is not in the script, so it was done ad hoc. It is now
reproducible — the pairing is what makes the interval tight enough to exclude 1.0 (naive bounds from
the two per-cell intervals would be [0.68, 2.90]).

### And it survives the power-table retraction

The ratio above uses the short-window `P_busy` (14.319 / 13.228 W) that Addendum 1 retracted.
`MAXN_gpu408` measures **17.192 W** on a 25 s window; `MAXN_gpu306` is still unmeasured. Sweeping
both:

| 408 busy | 306 busy | ratio | 95% CI |
|---|---|---|---|
| 14.32 (short-window) | 13.23 (×1.00) | 1.45× | [1.11, 1.96] |
| 14.32 | 15.21 (×1.15) | 1.57× | [1.20, 2.13] |
| **17.19 (measured)** | 13.23 (×1.00) | 1.31× | [1.00, 1.78] |
| **17.19 (measured)** | **15.21 (×1.15)** | **1.42×** | **[1.09, 1.93]** |
| 17.19 | 17.20 (×1.30) | 1.53× | [1.17, 2.08] |
| 17.19 | 24.07 (×1.82) | 1.91× | [1.46, 2.60] |

**The interval excludes 1.0 in all eight combinations tested** (worst case [1.00, 1.78], which is
the physically inconsistent one — correcting 408 upward while leaving 306 uncorrected). H4's
misranking does not depend on the power table being right.

### Merge warning

`origin/mikul/hw-sim` forked before 2026-12-01 and **deletes** `sim/results/headline.csv`,
`sim/results/phase_delay.csv`, `phase_dose.csv`, `phase_energy.csv` and their driver scripts, plus
reverting `sim/servo_power.py`'s per-phase additions. A naive merge drops the headline experiment and
the phase work. Merge with `--no-commit` and check the deletions.

### How our metric lines up with ActTune's

**The definitions agree, which is good news: we can cite them for the metric instead of defending
it.** ActTune: *"Energy per success is total episode GPU energy, including failures and gaps between
calls, divided by successes."* Ours: `E_succ = Σ_episodes E / successes`, failures in the numerator.
Same denominator, same failure-charging, same per-episode window.

Four differences, two of which matter:

| | ActTune | LoopWatt |
|---|---|---|
| **how power is obtained** | **integrated** from NVML samples at ~20 Hz, trapezoidal, first inference → final env step | **modelled**: `P_busy × (n_infer × L) + P_idle × (wall − busy)` from a two-state fit |
| **scope of the numerator** | GPU board only; **excludes CPU energy**, model load, resets, warmup | `AGX_MODULE` = `VDD_GPU_SOC` + `VDD_CPU_CV` + `VIN_SYS_5V0`, i.e. **includes CPU and carrier board**; optionally + actuator |
| success n | 2000 episodes per setting | 50 per d cell |
| power n | *"four matched episodes and one measurement per setting"* | 1 run per state, now with within-window sd |

**Difference 1 is a methodological loss for us and we should fix it.** Integrating sampled power
cannot be fooled by a devfreq ramp; a two-state model fitted to a short window can, and was — by
1.82×. We now have the sampler (`bench/rail_split.py`) and should switch `E_succ` to integrate
measured power over the episode rather than modelling it from `P_busy`/`P_idle`.

**Difference 2 cuts against our claim's size, and is worth knowing before writing related work.**
Recomputing our own result under ActTune's narrower scope, with measured steady-state power:

| scope | d=4 (408) | d=5 (306) | ratio |
|---|---|---|---|
| `AGX_MODULE` (ours) | 102.7 J | 146.2 J | **1.42× [1.09, 1.93]** |
| `VDD_GPU_SOC` (ActTune's) | 48.7 J | 64.1 J | **1.32× [1.01, 1.79]** |

Our broader numerator *inflates* the misranking, because the carrier board's 4.1 W idle makes the
longer, failure-heavy episodes at d=5 more expensive. Under ActTune's scope the effect is 1.32× and
**barely resolved**. Both should be reported. The broader scope is arguably the right one for a robot
— you pay for the whole board, not one rail — but that is an argument to make explicitly, not to
assume. It also reframes **ActTune's own 76.8%**: that headline is computed on a numerator which
excludes the rail that is 59% of our idle floor, so the same intervention measured at board level
would show a smaller percentage.

---

## Addendum 3, 2026-12-02: knob verification round 1 — one result, one void, one artifact

`bench/verify_knobs.sh` on the AGX. Board restored cleanly afterwards (MAXN, GPU 306–1300.5 MHz
unpinned, EMC cap 3199, 12/12 cores, `nvfancontrol` active — all verified by readback).
`results/knob_verify.csv`.

### Result: the GPU wait, if it spins, costs 551 mW — and fixing it is latency-free

A duty-cycle loop (≈100 ms of GPU work, then a 400 ms wait) with the wait implemented two ways:

| | `VDD_CPU_CV` busy | sd | `VDD_GPU_SOC` | module |
|---|---|---|---|---|
| wait = `time.sleep()` | 258 mW | 131.9 | 28292 mW | 34405 mW |
| wait = busy-wait | **809 mW** | 120.9 | 29184 mW | 35891 mW |

**Delta +551 mW on the CPU rail, ~4.4× the sample sd. The pre-stated gate was >200 mW: it passes.**
Module-level delta is +1486 mW.

This is the only CPU-side knob the screening rule could not kill in advance, because it costs zero
latency. At the operating point (d=4, L=184 ms of a 500 ms chunk) the board waits 63% of the time,
so a spinning wait would cost ≈0.35 W on average — about 3.4% of the 10.4 W chunk-average, or ~1% of
`E_succ`. Small, but free, and it is the same order as the entire CPU rail's ceiling, which is
consistent.

**What this does NOT establish: that the real SmolVLA loop spins.** The experiment prices the defect;
it does not detect it. The next step is to check whether lerobot's / torch's CUDA synchronisation
busy-waits at the operating point. Until then this is a *conditional* finding.

### Void: every EMC latency and busy-power cell

**My bug.** `verify_knobs.sh` took `/tmp/lw_gpu.lock` and then launched
`smolvlm_prefix_bench.py`, which takes the same lock — so the bench died immediately and every
"busy" window measured an idle board: `VDD_GPU_SOC` 2299 mW against 2668 mW at idle, busy n=2,
`/tmp/kv_prefix.csv` never created. I had documented this exact hazard for `run_rail_grid.sh`
two days earlier and then wrote it into the next script.

The live-clock sampler failed independently: it ran 20 s starting *before* `rail_split.py`'s 12 s
idle phase, so it sampled idle plus model-loading and reported **204 MHz — the idle minimum — for
every cap including uncapped**. At idle the EMC clock sits at its minimum whatever the cap, which is
precisely why a cap cannot be verified without loading the board. No cap was verified as applied.

### Unexpected and suggestive: the cap's saving appears to be on IDLE power

The idle windows were valid (n=14, sd 42–52 mW), and they show something the frontier never looked
for:

| cap | idle module power |
|---|---|
| **3199 (uncapped)** | **7051.7 mW** |
| 2133 | 6382.0 mW |
| 1600 | 6353.4 mW |
| 1331 | 6353.4 mW |
| 1066 | 6367.7 mW |

A ~690 mW gap at roughly **13× the scatter**, and it **matches the v1 hand-run's 0.68 W** — two
independent observations agreeing. Two further things stand out: the saving **saturates immediately
at 2133** (the four capped cells span 29 mW, half the sd), so there is no knee to find below it; and
the effect is on the **idle floor**, not on busy power, which is where the frontier was looking.
0.69 W is 9.8% of the 7.05 W idle floor, and idle is ~37–49% of chunk energy.

**Confounded, though:** the uncapped cell ran **first**, immediately after
`set_power_state.sh 0 max`. Warm-up is a live alternative explanation. The four capped cells being
flat argues against a cooling gradient (cooling would decline monotonically across them) but does
not settle it. Round 2 brackets the uncapped cell first *and* last.

### Artifact: the core-offlining cells measure nothing

`VDD_CPU_CV` read exactly **0.0 mW (sd 0.0, n=14)** at 8, 4 and 2 cores online, against **242.0 mW**
at 12 — and the rail reports normally again now the cores are back (969 mW). **Offlining cores makes
`tegrastats` stop reporting that rail.** The module total then fell by precisely the missing amount
(7272 → 7016 mW ≈ 242 mW), which reads like a saving and is not one.

The gate (>50 mW drop in idle `VDD_CPU_CV`) **cannot be evaluated from this run.** Round 2 reads the
INA3221 shunts directly — `in2_input` × `curr2_input` off
`/sys/bus/i2c/drivers/ina3221/1-0040/hwmon/hwmon1` — which is immune to it, and which cross-checks
against `tegrastats` to within a few mW when both work.

---

## Addendum 4, 2026-12-02: knob verification round 2 — the EMC cap is real; core offlining is below the instrument floor

`bench/verify_knobs2.sh`, `results/knob_verify2.csv`. Board restored and verified by readback (MAXN,
GPU 306–1300.5 unpinned, EMC cap 3199, 12/12 cores, `nvfancontrol` active).

### The EMC cap is a real idle-power saving, and the bracket proves it is not thermal

Idle power in **run order**, so the two uncapped brackets stay separate (keying by tag would average
them and destroy the comparison):

| # | cap | `VDD_GPU_SOC` | `VIN_SYS_5V0` | `VDD_CPU_CV` | module |
|---|---|---|---|---|---|
| 1 | 3199 (uncapped) | 2676.2 | 4133.3 | 242.6 | **7052.1** |
| 2 | 2133 | 2184.5 | 3926.3 | 242.9 | 6353.7 |
| 3 | 1066 | 2184.5 | 3922.9 | 242.9 | 6350.3 |
| 4 | 3199 (uncapped) | 2668.2 | 4113.2 | 242.6 | **7024.0** |

n=30 per cell, read straight off the INA3221 shunts.

- **Uncapped bracket drift: 28.1 mW** against a pre-stated gate of <300 mW. **The run is not
  thermally dominated** — which is what round 1 could not establish.
- **Capped cells sit 670.3 mW below the worse uncapped bracket**, gate >300 mW. **PASS.**
- This independently confirms the v1 hand-run's 0.68 W, now with the confound removed.

**Where it comes from:** `VDD_GPU_SOC` −491.7 mW (73%, the memory controller lives there) and
`VIN_SYS_5V0` −207.0 mW (31%, DRAM PHY and board). `VDD_CPU_CV` does not move (+0.3 mW), as expected.

**What it costs:** prefix latency 186.1 ms uncapped (IQR 0.9) against 194.2–194.9 ms for every cap
(IQR 0.4–0.5). **+8.6 ms, roughly 10–20× the IQR, resolved.** At the operating point
(`MODE_50W_gpu408`, L=184.4 ms, the d=4 boundary at 200 ms) +8.6 ms leaves **d unchanged at 4**, so
it passes the screening rule: **this knob costs zero delay steps.**

**What it is worth:** 0.670 W over the 63% of each chunk the board spends idle = 0.211 J of a 5.204 J
chunk, **−4.1% of SoC energy, ≈−0.8% of full `E_succ`**. Small, free, measured, and **the first
positive hardware result in the project.** Caveat: part 1 measured **idle only** — whether the cap
also lowers *busy* power is unmeasured (round 1's busy windows were void), so 4.1% is a lower bound.

**It saturates completely at 2133.** 2133 and 1066 differ by 3.4 mW at module level and their
`VDD_GPU_SOC` readings are *identical* (2184.5 both), and all four caps give the same latency to
within 0.7 ms. Two readings are consistent with that: either nothing below 2133 has further effect,
or **caps below 2133 are silently clamped to 2133.** The second is far more likely — a 2× bandwidth
cut producing zero change in either latency or power is implausible for a memory-bound prefix, and
the feasibility data's `emccap665` *did* move latency (146.0 ms). **We cannot separate them**, because
the live-clock read that would is exactly what the sampler bug cost: every cap printed `? MHz`
because the sampler wrote its file only after a loop that gets killed when the bench exits. Fixed
(it now checkpoints every iteration), and `tegrastats` does **not** expose `EMC_FREQ` on this board,
so that read needs root debugfs.

**Practically it does not matter:** 2133 is free and nothing below it helps, so the knee hunt is
over. Take 2133 and stop. The remaining question is only whether the cap also helps at
`MODE_50W_gpu408` specifically — part 1 ran at MAXN/max, and `set_power_state.sh`'s own table says
MODE_15W already caps EMC to 2133 while MODE_50W does not.

### Core offlining is closed, and for a better reason than the ceiling argument

Reading the shunts directly did **not** fix round 1's zeros — and the reason is the instrument:

```
INA3221 current readings are quantised to 20 mA (observed: 100, 80, 80, 40, 20, 20 mA)
at 12.12 V, one LSB = 242 mW

  cores12    242.6 mW = 1.00 LSB
  cores8       8.1 mW = 0.03 LSB
  cores4       0.0 mW = 0.00 LSB
  cores2       0.0 mW = 0.00 LSB
```

**Idle CPU power sits at exactly one LSB.** Offlining pushes it below the resolution floor, so the
instrument reports zero — round 1's "artifact" was not a `tegrastats` bug but the shunt's quantum,
and reading hwmon directly inherits it.

This closes the gate differently and more strongly than before. The gate was ">50 mW drop", and
**50 mW is a fifth of the smallest quantity this instrument can see.** But the same fact bounds the
knob: the entire idle CPU rail is ≤1 LSB, so the true saving lies in **[0, 242] mW**, which is
0.0765 J of a 5.204 J chunk — **≤1.5% of SoC energy, ≈0.4% of `E_succ`.** Unmeasurable here and
bounded below the threshold of interest. **Core offlining is closed on the bound, not on a
measurement, and no better instrument would change the decision.**

**Correction to Addendum 3 and to the per-rail table:** the AGX's idle `VDD_CPU_CV` of "242 mW"
should everywhere be read as **"≤1 LSB (242 mW)"**. The true value is somewhere in
[121, 363] mW. The C7/CC7 argument is unaffected and in fact strengthened — idle CPU power is at or
below what the board can measure — but the figure must not be quoted as a precise 242 mW, and the
"1.5% of a 17.1 W capability" claim inherits the same one-quantum uncertainty.

### Correction to the core-offlining table above: those cells are threshold crossings, not levels

The per-cell numbers (242.6 / 8.1 / 0.0 / 0.0 mW) invite the reading that offlining 12→8 cores saves
~234 mW. **It does not, and the `sd` column proves it.** Every sample on that rail can only be 0 or
242 mW, so a cell's mean fixes how many of its 30 samples read one LSB:

| cell | mean | sd observed | samples at 1 LSB | sd predicted |
|---|---|---|---|---|
| cores12 | 242.6 | 0.0 | **30 of 30** | 0.0 |
| cores8 | 8.1 | 44.3 | **1 of 30** | 44.3 |
| cores4 | 0.0 | 0.0 | 0 of 30 | 0.0 |
| cores2 | 0.0 | 0.0 | 0 of 30 | 0.0 |

Predicted sd matches observed to 0.1 mW, so the reconstruction is exact. The true idle current sits
on the 10 mA rounding boundary: a reading of 1 LSB means [10, 30) mA, a reading of 0 means < 10 mA.
**The real 12→8 change is bounded by half an LSB (121 mW) and could be ~2 mW** — slipping from 10.1
to 9.9 mA flips the reported value by a full 242 mW.

`sd = 0.0` over 30 samples means the rail is **pinned** to one side of a quantum, not that it is
stable; `sd = 44.3` means it is straddling one. Those two readings together are the signature of
measuring at the quantum, and should be treated as a measurement failure wherever they appear.

**Part 3 also had no bracket**, and `VDD_GPU_SOC` slid monotonically across its four cells —
2902.6 → 2862.2 → 2789.4 → 2693.1 mW. Offlining CPU cores cannot lower the GPU rail, so that 209 mW
slide is drift or cooling, the same confound part 1 bracketed away. Part 3's module totals are
therefore unreliable too.

**To measure this properly** one would hold a known CPU load (e.g. two cores pinned) during both
arms so each reading sits several LSBs above zero, then compare core counts at that load. We are not
going to: the entire idle rail is ≤1 LSB, so the knob's headroom is ≤242 mW ≈ 0.4% of `E_succ`, and
a better instrument would not change the decision. **Closed on the bound; the individual cell values
should not be quoted.**
