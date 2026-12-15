# LoopWatt

COMS 6998 (AI-Native Computing), Fall 2026 — Shawn Kathuria, Mikul Saravanan, Shiyao (Marcus) Lam.

A runtime controller picks, once per action chunk, a diffusion policy's denoising steps **K**,
execution horizon **T_a**, and the device's power state **S**, from the current task phase and the
remaining timing slack. The metric is **energy per successful task** — compute plus actuator energy,
over all attempts including failures, divided by successes. That denominator is the whole point: a
cheap inference that drops the peg costs a full retry, so joules-per-inference ranks configurations
wrongly.

**Write-ups live in a separate repo:** [`sucrammal/LoopWatt-documentation`](https://github.com/sucrammal/LoopWatt-documentation),
checked out locally at `../LoopWatt-documentation`. It holds the proposal, P1, and the P2 update for
Prof. Wan as LaTeX. **This** repo holds code, data and analysis. When a number changes, it changes
here first and the documentation repo cites it — never the reverse.

| | |
|---|---|
| Project in one page | [`docs/overview.md`](docs/overview.md) |
| P1 method and what each gate returned | [`docs/P1_guide.md`](docs/P1_guide.md) |
| P1 results: on-arm trials, async engine | [`docs/P1_results.md`](docs/P1_results.md) |
| **Latest checkpoint review (2026-12-02)** | [`docs/checkpoint_2026-12-02.md`](docs/checkpoint_2026-12-02.md) |
| Prior checkpoints | [`docs/checkpoint_2026-12-01.md`](docs/checkpoint_2026-12-01.md), [`docs/checkpoint_2026-11-30.md`](docs/checkpoint_2026-11-30.md), [`docs/checkpoint_2026-11-18.md`](docs/checkpoint_2026-11-18.md) |
| Training-config bugs and retrain commands | [`docs/retrain_brief_v2.md`](docs/retrain_brief_v2.md) |
| Jetson environments (two, both required) | [`jetson/README.md`](jetson/README.md) |

---

## Hypotheses

Use the **proposal's** numbering (`../LoopWatt-documentation/proposal/proposal.tex`). P2 silently
renumbered these into "H1 joint / H2 phase-aware / H3 offline proxy", which is *not* the same set and
has caused confusion across three documents. If you are writing something that cites a hypothesis,
cite the proposal's.

- **H1 (coupling).** The energy-optimal power state changes with K and T_a, and the optimal
  (K, T_a, S) differs across phases, so independent tuning misses savings. Reported as the per-phase
  decoupling gap `E_decoupled − E_joint`, labelled by which constraint binds (deadline, staleness, or
  neither).
- **H2 (savings).** LoopWatt has lower `E_succ` than baselines 0 (best static) and 4 (decoupled).
  Falsified if the 95% bootstrap interval on the difference includes zero.
- **H3 (no cost to success).** Success rate within a margin δ of Static-Max, δ fixed from pilot data.
- **H4 (actuator energy matters).** A meaningful share of savings comes from fewer or shorter
  attempts, so SoC-only accounting misranks configurations. *P2 dropped this; it is the one that
  matters most at a 20% success rate, and it is reinstated.*

---

## Where the project has been

### P1 (Oct 26) — hardware profile, six pre-committed gates

| Gate | Outcome |
|---|---|
| G1a fixed config feasible | Failed in PyTorch (K=16 is 671 ms against a 533 ms chunk); **passed** via the TensorRT U-Net hybrid (~128 ms, d=4) |
| G1b coupling exists | **Passed** — 4 distinct states win across the PyTorch grid, 3 across TensorRT |
| G2 DVFS vs race-to-idle | **DVFS wins.** `50W@408` cheapest in 8 of 12 cells; P_idle barely moves (7.7–9.8 W) while P_busy more than doubles |
| G3 switching granularity | **Run, and it answers the gate — the table said "never run" through three documents while `results/switch_overhead.csv` sat in the repo from Oct 26.** Recomputed, n=40 per kind: a **mode** switch (nvpmodel) takes 1076 ms to return and **1359 ms to stabilise**; a **clock** switch (devfreq within a mode) 58 ms to return and **441 ms to stabilise**. An in-flight switch costs the inference nothing measurable (median −20.8 ms). **Verdict: per-phase mode switching is impossible, not merely expensive** — grasp lasts 230 ms and transport 250 ms, so a 1359 ms transition exceeds all three non-reach phases combined. Clock switching is feasible only for phases longer than ~0.9 s |
| G4 TensorRT usable | **Passed** as a hybrid |
| G5 policy ≥ 12/20 | **Failed** — 0/10, 1/10, 3/10; every block fails at the same phase |
| G6 tegrastats calibrated | **Never evaluated.** No INA260 rig, so all power is uncalibrated module-rail `tegrastats` and actuator energy is unmeasured (H4 untestable) |

### P2 (Nov 13) and the checkpoint audit (Nov 18)

Full detail in [`docs/checkpoint_2026-11-18.md`](docs/checkpoint_2026-11-18.md). The load-bearing
results, all recomputed from committed CSVs:

- **Held-out generalisation gap 4.73×** (`e_gt`, 15 held-out episodes vs training). It *widened* from
  v1's 3.19× — the retrain did not improve generalisation.
- **K buys +0.28% held-out** against −8.96% on training episodes. Sampling error is only **9.9%** of
  held-out error (32.4% of training error), so K's best case is a tenth of the problem.
- **Drift gain < 1 in every phase** (0.647 insert … 0.839 release); K changes it by nothing
  (0.709 vs 0.714). The policy corrects its own drift; it does not amplify.
- **Ladder: 4/20** full successes, Wilson [8.1%, 41.6%]. All loss in two transitions —
  over-slot→contact 9/16, contact→insert 4/9. Task solved except the last two centimetres.
- **Power plateau is real**: `50W/306` vs `50W/408` = 0.011 ± 0.011 W (1.0 SE, indistinguishable);
  408→510 = 0.069 ± 0.011 W (6.5 SE, resolved). Median within-cell sd across 96 replicated AGX cells
  is **0.024 W** — that is the measurement floor for any power claim here.

**Three P2 numbers did not survive the audit, all in the same direction:**

1. The per-phase delay profile ("approach +35% at d=6, insert +10%") came from the **training**
   sweep, and the +35% is at d=8. Held-out: approach +28.9%, insert +19.9% — **1.45×, not 3.5×**.
2. "Insert is delay-insensitive" is an **overfitting artifact**. On training episodes it saturates
   (+9.8% at d=6, +11.0% at d=16); on held-out it climbs to +53.8%.
3. The 8.01 W headline is the best *runtime-switchable* state. `MODE_15W_gpu306 K=4 T_a=32` runs at
   **7.31 W**, 8.6% cheaper, excluded only by a `live` regex in `join_table.py`.

---

## Where we are now (2026-11-25): pivoting to simulation

Two findings force the pivot.

**1. The power knobs are not coupled enough to pay.** The argmin power state does move with (K, T_a)
— 4 distinct optima on the AGX, 4 on the Orin Nano — which is H1's mechanism. But
`E_decoupled − E_joint` is **0.080 W (1.0%) on the AGX** and **0.138 W (2.6%) on the Nano**.
Decoupled tuning captures 97–99%. The mechanism is now understood: the coupling runs through
*latency*, and latency acts by **excluding** low clocks via the chunk deadline
(`L > T_a × 33.3 ms` predicts stalls on 96/96 Nano cells, zero disagreements), not by shifting the
optimum smoothly. Once K is low enough that the deadline stops binding, every clock in the plateau is
equivalent and joint tuning has nothing left to find.

**2. The offline evaluation cannot price K, and the real task cannot be solved.** The policy at
maximum algorithmic budget still failed the eval task (4/20). Both offline metrics are invariant to K
— `e_gt` moves +0.28%, and `e_joint` only measures whether the sampler moved, not whether it moved
somewhere right. A proxy that cannot distinguish configurations cannot drive a controller.

**Therefore:** move the experiment into **LIBERO** simulation, and search for a knob pair that
actually couples.

- Sim removes the two things that blocked every measurement: a 20% success rate that made
  `E_succ` dominated by its denominator, and n=20 trials when separating 20% from 40% needs ~100 per
  arm. LIBERO gives n=200+ per cell at no bench cost.
- The hardware grid **stays real**. Simulated watts cannot support an energy claim. Stage 1 (latency
  and power per configuration, measured on the Jetsons) remains hardware-measured; sim replaces
  stage 2 (the policy quality profile) and the closed-loop evaluation.
- **Open question driving the next work:** which algorithmic knob couples to a power knob strongly
  enough to beat decoupled tuning? **K is ruled out** — more flow steps buy sampling variance, not
  accuracy, so K=1 is cheapest *and* best. **Every latency knob is also closed** on this checkpoint:
  resolution, camera subset and VLM depth each score 0/10 at d=0, with the delay removed, so the
  loss is pure accuracy. The prefix is the SigLIP vision encoder, so VLM depth 16→4 moves it only
  12%.

  **The binding constraint is staleness, and the budget is ~500 ms.** The first staleness sweep
  measured a naive async time base — executing chunk index 0 of a chunk computed from a d-step-old
  observation, which replays an action meant for d steps ago. Aligned (index d, what hardware does)
  the curve is **flat at 6–7/10 to d=10** and collapses at d=14. It is staleness and not the chunk
  deadline: `d=5, T_a=4` stalls every chunk and scores 7/10, while `d=14, T_a=20` never stalls and
  scores 0/10. So `L ≤ T_a·dt` does not bind in sim, and stalling is nearly free. Full tables in
  [`docs/libero_plan.md`](docs/libero_plan.md) ("the async baseline was mis-specified").
  **Replicated at a fresh seed (2026-12-01), n=20, seed 2000:** sync d=0 **15/20**, naive d=10
  **0/20**, aligned d=10 **10/20**, paired exact McNemar **p=0.0020** — all three pre-stated gates
  passed. The two d=10 cells differ in the chunk index only (`ZEROS` is bit-exact against plain
  sampling at K=1), so `E_succ` goes from infinite to 543 J for free. `sim/run_headline.sh` →
  `sim/results/headline.csv`.

  **And the budget is now priced.** `analysis/slack_value.py` against
  `results/smolvla_feasibility.csv` (the one file with SmolVLA latency *and* AGX power on the same
  cells): a 500 ms budget buys **17.2% of chunk energy, +2.07 W mean, over a 100 ms budget — but
  only the first 80 ms of the 400.** The frontier saturates at L=178 ms (`MAXN_gpu408`,
  trt_fp16_expert, 5.005 J/chunk) because idle is **49% of chunk energy** at that state
  (`P_idle` = 7.62 W) and no latency knob reaches the idle floor. Note the contrast that decides the
  project's shape: 1.0% is what a *controller* adds over static tuning; 17.2% is what *static*
  tuning gains when the budget grows. n=1 per cell, so the sign is safe against the 0.024 W floor
  and the magnitude is not.

  **Staleness is NOT one number: delay dominates, the horizon is nearly free.** Matched-pair
  validation of the chunk sweep, `sim/run_staleness_split.sh` → `analysis/staleness_split.py`, nine
  cells at seed 5000 over the same 50 initial states, so every comparison is paired. A cell
  `(d, T_a)` executes chunk indices `d … d+T_a−1`, so its *mean chunk index* is `d + (T_a−1)/2`; the
  project had assumed that one number summarises what the policy suffers. It does not. Holding the
  mean index equal and varying only the split between a constant lag (`d`) and an open-loop ramp
  (`T_a`):

  | pair | mean idx | ramp `(d,T_a)` | lag `(d,T_a)` | ramp | lag | discordant | p |
  |---|---|---|---|---|---|---|---|
  | A | 8.5 | (4, 10) | (6, 6) | 62% | 72% | 3–8 | 0.2266 |
  | B | 11.5 | (2, 20) | (7, 10) | **84%** | 52% | 17–1 | **0.0001** |
  | C | 13.5 | (4, 20) | (9, 10) | **80%** | 52% | 17–3 | **0.0026** |
  | D | 18.5 | (4, 30) | (9, 20) | **68%** | 6% | 31–0 | **0.0000** |

  G-1 PASS (3 of 4 pairs resolved, all favouring the ramp). G-3 PASS: the `(4,10)` replicate read
  31/50 = 62%, inside the Wilson interval of both priors (34/50, 37/50).

  **But read G-2 before quoting G-1.** At `d=4`, success across `T_a` = 10/20/30/40 is
  62/80/68/68% — **flat** (10 vs 40 paired, 8–11 discordant, **p=0.6476**). So the mechanism is not
  really "a ramp beats a lag"; it is that **`d` is the expensive knob and `T_a` is nearly free**, up
  to 2 s of open-loop execution. Pair A, the lowest-contrast pair, in fact favoured the *lag*
  (62% vs 72%, unresolved) — the direction is not universal, it is noise where `d` barely differs.

  **The one cell that breaks the pattern is the interesting one.** `(d=9, T_a=20)` scored **3/50 =
  6%**, where `(d=9, T_a=10)` scored 52% and `(d=4, T_a=30)` scored 68%. Neither knob alone predicts
  that: the horizon is free at `d=4` and ruinous at `d=9`. So there is a genuine **interaction** —
  the horizon is free only while the delay is small, and the honest claim is two-dimensional, not
  one number and not two independent terms.

  **Why it matters for scheduling.** A power scheduler can spend staleness on the horizon almost for
  free, and `T_a` costs nothing to change (no clock settling, no switch); `d` is what a slower clock
  buys you, and `d` is what the policy actually charges for. Long chunk at small `d` is both the
  accuracy-best and the energy-best corner, because a longer chunk also amortises the prefix over
  more control steps. That corner was not predicted by the mean-staleness model the project had been
  using.

  ### The operating point (use this unless you have a reason not to)

  | | |
  |---|---|
  | **Policy** | `HuggingFaceVLA/smolvla_libero`, K=1, T_a=10, 2 cameras, res 512 (checkpoint's own) |
  | **Time base** | aligned — execute chunk index `d`, never 0. `--rtc guided --rtc-schedule ZEROS` |
  | **Latency target** | **L ≈ 200 ms (d=4).** The energy optimum sits *at* the success curve's knee — spend latency up to d=4 and not one step past it |
  | **AGX state** | `MODE_50W_gpu408` + TensorRT fp16 expert, L=184.4 ms, d=4 |
  | **`E_succ`** | 360 J/success (74% success) |

  **Superseded 2026-12-01:** the earlier recommendation of `MAXN_gpu1300_emccap2133` at d=2 (355 J)
  came from a power table measured over **1.5–3 s windows** (`--iters 15`), which understates fast
  states by 1.82x and slow ones by only 1.16x — a non-uniform bias toward exactly the state it
  picked. On 25 s steady-state windows (`bench/run_rail_grid.sh`) busy power spans 16.1–50.5 W, a
  **3.1x range, not a plateau**, and the optimum moves to d=4. Addendum 2's sensitivity row
  predicted this at ~1.8x; the measured factor is 1.82x.

  **The exchange rate, which prices every hardware knob.** Success is **flat from d=2 to d=4**
  (paired McNemar p=1.0 on both links, n=50 shared initial states), so the first ~200 ms of latency
  is genuinely free. Past the knee it is not: d=4 → d=8 is 74% → 52% (p=0.0074) and d=4 → d=10 is
  74% → 44% (p=0.0001). Priced in `E_succ` from the d=2 anchor: +50 ms **+5.8%**, +100 ms **+5.8%**,
  +200 ms **+63.0%**.

  **The screening rule (2026-12-02, supersedes the "~100 ms" phrasing): a hardware knob is worth
  measuring only if it costs ZERO delay steps.** One step from d=4 raises the arm-only `E_succ`
  floor — the cost no power knob can recover — from **266 J to 370 J**, already above the 360 J
  reference, against a total SoC budget of ~48 J per successful episode. Solving for the busy power
  a d=6/7/8 state would need to tie returns *below the 7.06 W measured idle floor* even with the arm
  excluded. **There is no power saving on this board that buys back one delay step.** d=2 → d=4 is
  free only because success is flat there (paired p=1.0); that was never a licence to spend into the
  decline. Regenerate with `python3 analysis/e_succ_frontier.py`.

  **The curve's SHAPE transports to a second task; its LEVEL and KNEE do not (2026-12-02).**
  `sim/run_second_task.sh` → `sim/results/second_task.csv`, n=50/cell, seed 3000, same checkpoint:

  | delay | `libero_spatial[0]` | `libero_object[0]` |
  |---|---|---|
  | d=2 | 38/50 (76%) | **50/50 (100%)** |
  | d=4 | 37/50 (74%) | **50/50 (100%)** |
  | d=8 | 26/50 (52%) | 47/50 (94%) |
  | d=12 | 11/50 (22%) | 13/50 (26%) |

  All three pre-stated gates passed — flat knee (paired p=1.0), collapse by d=12 (p=0.0000), usable
  level — so "flat, then a cliff" is a property of async chunked control and not of one task. **But
  on `libero_object` the knee is at d=8, not d=4, so the curve is far FLATTER and a power state that
  costs delay is correspondingly cheaper there.** There is no single global latency budget; it has to
  be measured per task. (The mechanism is the slope, not the 100% level — see the next paragraph.)

  **DELAY TOLERANCE, not success level, is what decides whether power tuning pays. (Corrected
  2026-12-02 — the first version of this paragraph claimed a `1/p` amplifier and was WRONG.)**

  `E_succ = (E_ok − E_fail) + E_fail/p`. With our magnitudes (`E_ok` ≈ 165 J, `E_fail` ≈ 545 J, a
  failure running 285 steps against 80) that is `−380 + 545/p`. The **relative** cost of losing one
  point of success is therefore **U-shaped, not amplified at low p**: 3.34% at p=1.00, 3.12% at 0.94,
  **2.83% at 0.74** (the minimum sits near 0.70), 3.13% at 0.50, 4.89% at 0.26. It is marginally
  *cheaper* to lose a point at 74% than at 100%. **Do not claim `1/p` amplifies the misranking.**

  What actually separates our two tasks is the **slope of the success curve**, i.e. how much accuracy
  the task loses per tick of added delay:

  | task | success lost per tick | `E_succ` cost per tick |
  |---|---|---|
  | `spatial[0]` (hard), d=4→5 | **−12 points** | **+40.0%** |
  | `object[0]` (easy), d=4→8 | **−1.5 points** | **+5.3%** |

  An 8× difference in slope produces a 7.5× difference in the energy penalty. The success *level* is
  almost incidental; **delay tolerance is the load-bearing task property.** So the claim to make is
  not "our effect needs hard tasks" (which reads as task-selection) but **"the value of power tuning
  is set by the task's delay tolerance, which varies 8× across the two tasks we measured."**

  **Retracted in the same breath: the claim that ActTune's 4.15-point DVFS gain is explained by their
  97–98% success.** Their reported success drops are across *precisions*, not across power states, so
  that was an apples-to-oranges comparison. The supportable statement is narrower and is a gap rather
  than a claim about their numbers: **they report no success-vs-delay curve, so their delay tolerance
  is unknown.**

  **B3 is therefore a specific answerable question:** what is the distribution of *delay tolerance*
  (not just success level) across LIBERO tasks? Sweep all 10 `libero_spatial` tasks at d=4 and d=8,
  n=20 each, ~2 h sim — the two delays give the slope directly. **Desk-blocking: nothing gets written
  up before this clears**, because it decides whether the headline is a measured task property or a
  task-selection artifact.

  **H4 is resolved as of 2026-12-02.** Mikul's paired `E_succ`: 408 (d=4) 96 J [69-136] vs 306 (d=5)
  135 J [93-200], ratio **1.40x [1.07, 1.90]** — the interval excludes 1.0. It pools the resolved
  energy difference with the borderline success difference, so it has more power than the
  success-only McNemar (7-1 discordant, p=0.0703), which should still be reported as the
  conservative component. Agrees with this repo's independent SoC-only 94.7 J for `MAXN_gpu408`.

  **H4's 41% misranking is the project's headline and TWO things it needs are unsettled.** It
  requires watts-tuning to pick `MAXN_gpu306` (d=5, 62%) where `E_succ`-tuning picks d=4 (74%).
  (a) That success gap is **not statistically resolved**: paired exact McNemar on the 50 shared
  initial states is 7-1 discordant, **p=0.0703**. Every other link in the curve is resolved — flat
  d=2..4 (p=1.0) and d=4 beats d>=8 (p<=0.0074) — but this is the one the headline needs. n~100
  would settle it (~2 h of sim). (b) `MAXN_gpu306` has **no steady-state power measurement**; its
  ~509 J comes from scaling the short-window figure by 1.15x, and retraction-by-inherited-scaling is
  exactly what just happened once. Both are step 1 and step 2 in the new checkpoint.

  **Notability caveat, rewritten 2026-12-02 after reading the full text.**
  [ActTune](https://arxiv.org/abs/2610.08444) is **primarily a QUANTISATION paper** — the 12-01 audit
  mischaracterised it as a per-call DVFS paper. Its main knob is per-layer precision
  (W4A16/W4A8/W4A4) chosen before each call by a 3-leaf decision tree over motion and gripper
  features; GPU frequency and power cap are secondary, from an offline lookup table. The 76.8%
  headline is mostly quantisation plus custom INT4×INT4 kernels. **The number that matters to us:
  their operating-point ablation beats the best FIXED operating point by only 4.15 points** (400
  episodes), which is consistent with our own 1.0% decoupling gap. **Do not explain that 4.15 by
  their 97–98% success** — that claim was made and retracted above; their success drops are across
  *precisions*, not power states. The supportable statement is the narrower one: they report no
  success-vs-delay curve, so their delay tolerance is unknown.

  It still defines energy per success identically and evaluates on LIBERO, so **the original framing
  is largely scooped.** What remains unclaimed, each verified against the full text: the **memory
  clock** (§3.4 verbatim, *"Comparisons use the same memory frequency"* — never studied, not listed
  as a limitation), **embedded hardware** (RTX A6000 only), a **success-vs-delay curve** (none; their
  latency constraint is an assumed **+10% budget**), and **switching cost** (said to be "included",
  never quantified, and they gate changes to ≥2 calls apart). Their only stated limitation is
  *"Validation on physical robots remains future work."*

  **No artifacts released** — no code, weight banks, decision tree or lookup tables; GitHub search
  returns zero. The base checkpoints ARE public (`moojink/openvla-7b-oft-finetuned-libero-*`, MIT,
  8B BF16; `gs://openpi-assets/checkpoints/pi05_libero`, licence unstated), so their **models** are
  reusable and their **method** is not. Do not attempt to replicate their quantisation: it needs AWQ
  calibration, action-Jacobian weighting, the decision tree and unreleased INT4×INT4 kernels ported
  from sm_86 to sm_87.

  ### "Don't Run with Scissors" (ICLR 2026 submission 21771) — the sparsity paper

  Read 2026-12-07 from `~/Downloads/21771_Don_t_Run_with_Scissors_.pdf`, 21 pages, double-blind.
  *"Pruning Breaks VLA Models but They Can Be Recovered."* Project page
  `https://gluestick-vla.github.io/`.

  **The finding we care about.** Pruning a VLA at the sparsity levels LLMs tolerate fine is
  catastrophic. Their Table 1, LIBERO:

  | model | method | success | unsafe episodes |
  |---|---|---|---|
  | OpenVLA | dense | 85.2% | 33.4% |
  | OpenVLA | Magnitude 50% 2:4 | **0.0%** | 46.4% |
  | OpenVLA | Wanda 50% 2:4 | **0.0%** | 51.6% |
  | NaVILA | dense | 43.0% | 23.0% |
  | NaVILA | Magnitude 50% 2:4 | **0.0%** | 100.0% |

  For contrast they cite LLaMA-2-70B losing 7.13% (Magnitude) / 2.94% (Wanda) at the *same* 50% 2:4,
  and LLaVA-7B losing 12.5%. So the VLA penalty is an order of magnitude worse than the VLM penalty.

  **Their mechanism (Figure 2), which is the part worth stealing.** They SVD equal-sized language-
  backbone layers of OpenVLA, LLaMA-2-7B and Qwen2-VL-7B. LLM/VLM spectra are anisotropic — steep
  drop, long tail — so energy concentrates in a few directions and pruning trims low-energy ones.
  **VLA spectra are visibly flatter**, so energy is spread across many directions and even
  small-magnitude weights carry signal. That is a *structural* reason a VLA has no cheap weights, and
  it is the cleanest available explanation for why this project found every knob degenerate: a
  policy whose weight spectrum is flat has no slack to give up gradually.

  **GLUESTICK, their method.** Per linear layer, take the gap `W_gap = W_dense − W_pruned`, keep its
  top-`r` singular directions (`A = U_r Σ_r`, `B = V_r`), and apply at inference as
  `h(x) = W_pruned·x + A(Bᵀx)`. Training-free, pruning-agnostic, one-time offline SVD. Costs
  `O((d_in + d_out)·r)` on top of the sparse matmul against `O(d_in·d_out)` dense. At r=500 it
  recovers ~50% of lost success (LIBERO mean −35.7 vs Full Sparse −72.4).

  Their Table 2, change in success relative to dense, averaged over OpenVLA and WorldVLA:

  | method | Spatial | Object | Goal | Long | mean |
  |---|---|---|---|---|---|
  | Full Sparse | −85.2 | −72.4 | −76.2 | −55.8 | −72.4 |
  | Sparse language backbone | −69.5 | −57.3 | −58.5 | −49.3 | −58.7 |
  | Memory-matched sparse LBB | −71.6 | −57.9 | −57.8 | −49.8 | −59.3 |
  | GLUESTICK-500 | −32.8 | −34.9 | −32.9 | −42.2 | −35.7 |

  **Why this is the knob this project needed.** `r` interpolates the endpoints *exactly* — r=0 is the
  pruned model, r=min(d_in,d_out) reconstructs dense — and monotonically between them by
  Eckart–Young. So unlike K, T_a, resolution and VLM depth, it cannot be degenerate by construction.
  Implemented in [`sim/compress.py`](sim/compress.py) with a self-check that verifies all three
  properties (full rank → dense to 2e-06, r=0 bit-equal to pruned, residual falls 4.88 → 2.07 →
  1.18 → 0.00).

  **The gaps, each checked against the full text.**
  1. **No efficiency is measured anywhere in the paper.** No latency, no throughput, no energy, no
     watts. Power is *cited* (Han et al., 2016) and never measured; the only efficiency axis they
     quantify is VRAM. So the efficiency half of their efficiency–accuracy trade is unquantified —
     and that is exactly this project's instrument.
  2. **One rank.** They report GLUESTICK-500 only, so the accuracy-vs-rank curve and its knee are
     absent. `r` is their own headline hyperparameter and its sweep is not in the paper.
  3. **No success-vs-sparsity curve.** Only dense and 50% 2:4. The shape in between is unmeasured;
     `sim/run_compress_screen.sh` measures it.
  4. **Synchronous evaluation, so their correction's latency is free.** Nothing in the paper has a
     delay, an action chunk executing against a clock, or an async controller. On real hardware the
     correction's extra matmul raises L, which raises `d`, which costs success — so the rank that is
     best for them is not the rank that is best on a robot. **That is our contribution and it needs
     no sparse-kernel work**, because the correction is real float matmul even in our harness.
  5. **The safety result is striking but confounded.** Unsafe-episode rate *rises* under pruning
     (33.4% → 46.4%/51.6%). At 0.0% success, though, a pruned model is flailing for the full episode,
     so more collisions may be a consequence of failing rather than of being less safe per unit of
     progress. They do not normalise by episode length or by progress.

  **Reproduced on our side (2026-12-07):** 2:4 magnitude sparsity on SmolVLA scored **0/2 at d=0**
  against a dense 16/20 = 80%, i.e. the collapse transports to a 500M policy a tenth the size of
  OpenVLA. Note this is *magnitude*, not Wanda; the paper found both go to 0.0%, so magnitude is a
  fair screen, but a magnitude cliff does not prove a Wanda cliff at the same level.

  **The full screen (2026-12-08), seed 6000, n=20, d=0, `libero_spatial[0]`, paired initial states.**
  `sim/run_compress_screen.sh` → `analysis/compress_screen.py`. This measures the curve the paper does
  not report: it has dense and 50% 2:4 and nothing in between.

  | setting | success | % of dense | paired vs dense |
  |---|---|---|---|
  | dense | 16/20 (80%) | 100% | reference |
  | sparsity 0.1 | 12/20 (60%) | 75% | 4–0, p=0.1250 |
  | sparsity 0.2 | 14/20 (70%) | 88% | 3–1, p=0.6250 |
  | sparsity 0.3 | 9/20 (45%) | 56% | 8–1, **p=0.0391** |
  | sparsity 0.4 | 0/20 (0%) | 0% | 16–0, **p<0.0001** |
  | sparsity 0.5 | 0/20 (0%) | 0% | 16–0, **p<0.0001** |
  | 2:4 | 0/20 (0%) | 0% | 16–0, **p<0.0001** |
  | 8-bit weights | 15/20 (75%) | 94% | 1–0, p=1.0000 |
  | 6-bit weights | 16/20 (80%) | 100% | 1–1, p=1.0000 |
  | 4-bit weights | 6/20 (30%) | 38% | 12–2, **p=0.0129** |

  **G-A PASS, G-B PASS, G-C knee at sparsity 0.3.** Sparsity is a *dial* from 0 to 0.3 and a *cliff*
  at 0.4 — so there are usable intermediate operating points, which is what every earlier knob lacked.

  **Quantization has its own cliff, between 6 and 4 bits.** 6-bit is free (80%, identical to dense);
  4-bit costs 50 points and resolves. **This corrects a claim made earlier in the day** that
  quantization is uniformly degenerate — it is degenerate only down to 6 bits. It sits in tension with
  ActTune (W4A8/W4A4 at 97–98% where our naive 4-bit is 30%), and the likely resolution is that the
  gap *is* their method: AWQ calibration, action-Jacobian weighting and a per-layer decision tree,
  against our uniform round-to-nearest on all 526 layers. Confounded by model size (500M is more
  quantization-sensitive than 7B) and by weight-only vs weight-and-activation, so read it as a measure
  of what their calibration buys and not as a refutation.

  **GLUESTICK's rank is DEAD on SmolVLA (2026-12-08), and the reason is arithmetic.** Seed 7000,
  n=20, d=0, `sim/run_gluestick_sweep.sh` → `analysis/gluestick_sweep.py`.

  | rank | success | L_med ms | vs dense |
  |---|---|---|---|
  | dense | 15/20 (75%) | 314.9 | reference |
  | 0 (pruned) | 0/20 | 319.8 | 15–0, **p=0.0001** |
  | 8 | 0/20 | 376.7 | 15–0, **p=0.0001** |
  | 32 | 0/20 | 384.5 | 15–0, **p=0.0001** |
  | 128 | 0/20 | 418.0 | 15–0, **p=0.0001** |
  | 512 | 0/20 | 547.9 | 15–0, **p=0.0001** |

  **G-1 FAIL** — every rank sits at the pruned floor, so there is no intermediate operating point and
  rank is a switch, not a dial. **G-2 PASS** — rank costs 228.1 ms end to end, monotone, 4.56 control
  ticks. **G-3 FAIL** — every `E_succ` is infinite because p=0.

  **This is NOT a bug: the correction demonstrably works.** Frozen observation, identical sampling
  noise, CPU: mean |action − dense| is **0.679 at rank 0 and 0.167 at rank 512**, so the correction
  closes **75% of the output gap** — and rank 0 vs rank 512 differ by 0.737, which rules out a
  bypassed `forward`. So the knob recovers the weights and the policy's *outputs*, and recovers
  **none** of the task success. That is the standing warning about self-consistency metrics
  (`knob_screen.py`: "a SMALL deviation proves nothing... it cannot tell a good action from a
  confident wrong one") landing exactly as written — 75% of the deviation closed, 0 of 15 episodes
  back.

  **The arithmetic that kills it.** 2:4 removes 254M weights across the 526 layers. The correction
  bank is `R·(d_in + d_out)` per layer, so **break-even is rank 247** — above that the bank costs more
  memory than the pruning saved (rank 512's bank is 495M params, a net **+241M** against dense). Every
  rank inside the useful range ≤247 scores 0/20. **So on this policy there is no rank that both
  recovers success and saves memory**, and the ranks that might recover (near full rank, which
  reconstructs dense exactly) are not compression at all.

  **Why it works for them and not for us, which sharpens their own mechanism.** They report rank 500
  recovering ~50% of lost success on OpenVLA-7B, whose layers are ~4096 wide — so rank 500 is ~12% of
  full rank. Ours is rank 512 on ~960-wide layers = **53% of full rank, five times more relative
  correction, for zero recovery.** So the difference is not rank, it is the model: their flat-spectrum
  finding says VLA signal is spread across all directions, and a 500M policy has no redundancy to
  spare once half its weights are gone. Their mechanism, taken to its conclusion, predicts our result.

  Incidental and worth knowing: rank 8 already costs **+57 ms** over rank 0 for a bank of only 8M
  params. The correction's cost is **launch-overhead-bound, not FLOP-bound** — it is 526 extra tiny
  matmuls — so its measured cost is far worse than its FLOP count suggests on this hardware.

  **B3, partly answered (2026-12-08).** All 10 `libero_spatial` tasks at d=4 and d=8, n=20, seed 8000,
  `analysis/task_distribution.py`. Delay tolerance in points of success lost per tick: min −3.8, Q1
  −1.6, **median 0.6**, Q3 2.8, max 5.0, IQR 4.4. **G-2 PASS: task 0 (2.5 pts/tick) sits inside the
  IQR**, so the project's single-task results are not built on an outlier task, and B3 narrows to a
  caveat about success *level*. **But G-3 fails: 0 of 10 tasks resolve at p<0.05, and 4 of 10 have a
  negative slope** (success rose with delay). At n=20 the d=4→d=8 bracket is inside the noise band for
  most of the suite, so the IQR is an **upper bound** on the true spread, not an estimate of it. Do
  not quote a max/min ratio from it.

  **The critique we can make, priced (`analysis/acttune_budget.py`):** a percentage latency budget
  cannot see a quantisation boundary. **13 of our 24 measured states cross a delay step inside
  ActTune's own +10% budget**, worst case +40.0% of `E_succ` (`MODE_50W_gpu816 native`, 4.2 ms of
  free latency); and across the 11 non-crossing states there is a mean **37.2 ms free against a
  16.3 ms budget — 2.28× more room than the rule permits.** Too loose and too strict at once. The
  replacement is a **design rule, not a controller** (controllers add ~1% here): *spend latency up to
  the quantisation boundary, never past it.*

  **Current order of work is the ordered plan in
  [`docs/checkpoint_2026-12-01.md`](docs/checkpoint_2026-12-01.md)**, with pre-stated gates: (1)
  n=100 at d=4/d=5 to settle the headline, ~2 h sim; (2) `MAXN_gpu306` on a 25 s window, ~5 min
  board; (3) replicate the four re-measured states x3; (4) a second LIBERO suite; (5) the
  sleep-vs-spin check; (6) the EMC knee at 1600/1331/1066 via `/sys/kernel/nvpmodel_clk_cap/emc`;
  (7) the INA260 rig.

  **The one hardware knob that pays: cap EMC to 2133 MHz** via
  `/sys/kernel/nvpmodel_clk_cap/emc`. **It saturates at 2133** — 1066 is within the replicate floor
  at every cell measured, so there is no knee below it to hunt.

  **Measured on BUSY power 2026-12-02 (`bench/emc_precision_grid.sh` → `results/emc_precision.csv`,
  graded by `analysis/e2_grade.py`).** 22 s steady-state windows, uncapped bracketed first and last,
  drift ≤272.8 mW against a 300 mW gate:

  | clock | precision | capping to 2133 saves |
  |---|---|---|
  | gpu1300 | float32 | −3076 mW (−6.1%) |
  | gpu1300 | float16 | **−5269 mW (−13.7%)** |
  | gpu408 | float32 | −939 mW (−5.5%) |
  | gpu408 | float16 | −1259 mW (−7.4%) |

  **This supersedes the earlier 670.3 mW figure, which was IDLE-only** and which these numbers
  confirm was a lower bound — by 8× at gpu1300/float16.

  **The cap is worth +71% more at float16 than float32** (gpu1300; +34% at gpu408). Since ActTune's
  primary knob *is* precision and it fixes the memory clock, it collects the smaller number by
  construction. **Claim the magnitude, never the argmin** — the in-script verdict claimed the optimum
  moves with precision and that was retracted the same day: both precisions saturate by 2133 and 1066
  is within the floor (36 and 136 mW apart). Compare every margin against the floor before calling an
  argmin a finding.

  **One cell was DISQUALIFIED on the zero-delay-step rule, and it is the rule's best illustration:**
  `gpu408 float16` sat at L_est 149.7 ms, **0.3 ms** under the 150 ms boundary; the cap added 1.8 ms
  and pushed d from 3 to 4. A 7.4% power saving destroyed by crossing a boundary it had 0.3 ms of
  room on.

  **The float16 prefix is ~3.9× faster than float32 — and that win is ALREADY BANKED. Closed
  2026-12-08; B6 is moot.** The 3.9× replicates exactly on the AGX
  (`bench/prefix_precision_check.py`, gpu1300, 12 rounds): **186.0 → 47.9 ms, 3.88×**, confirming
  float32 misses tensor cores. But the comparison was against a configuration the project never ran.
  **The shipped checkpoint's VLM is already bfloat16** (`--dtype native` = "VLM and expert in bf16,
  projections in fp32"), and **bf16 measures 46.1 ms — statistically tied with fp16's 47.9 ms**
  (4.03× vs 3.88×). The speedup is a tensor-core effect, not an fp16 effect, and bf16 already
  collects it. Composition confirms it: 46.1 ms bf16 prefix + 45.6 ms expert = 91.7 ms, which is
  exactly the `native` latency measured at `MAXN_gpu1300_emccap2133`. **Switching the prefix to fp16
  would cost +1.8 ms.** The earlier 60.8 ms figure compared an fp16 prefix against an fp32 baseline
  and is not a saving against anything deployed. Do not quote it.

  **The accuracy objection (B6) is answered anyway, and the answer is the useful part.** The right
  bar was never fp32 — it is the bf16 the checkpoint already ships. Relative deviation from an fp32
  reference: **fp16 2.82e-03 (vision) / 2.86e-02 (text) against bf16 2.18e-02 / 1.17e-01** — so fp16
  is **7.7× more accurate on the vision tower and 4.1× on the text stack**, at the same latency, with
  every output finite (largest |output| 30.9 against fp16's 65504 ceiling, so overflow was never a
  real risk here). **Design note: if running half precision, fp16 strictly dominates bf16 on this
  model** — same speed, less deviation. That is free numerical margin, not a speedup.

  ### Phase-conditioned delay: RETRACTED (2026-12-08). The treatment never applied.

  `sim/run_phase_delay.sh` with `PHASE_LIST`/`SEED` → `sim/results/phase_retreat.csv` →
  `analysis/phase_delay_grade.py`. n=50, seed 9000, `libero_spatial[0]`, paired on initial state.
  d=2 (100 ms) for the whole episode except one phase at d=14 (700 ms), a **7× latency increase**.

  | phase at d=14 | share of episode | success | vs all-fast reference |
  |---|---|---|---|
  | *(none, reference)* | — | 39/50 (78%) | reference |
  | **retreat** | **22.9%** | **39/50 (78%)** | **1–1 discordant, p=1.0000** |
  | place | 6.7% | 26/50 (52%) | 13–0, **p=0.0002** |
  | grasp *(n=10 pilot)* | 4.0% | 9/10 | — |
  | transport *(n=10 pilot)* | 1.8% | 9/10 | — |
  | reach *(n=10 pilot)* | 64.2% | **0/10** | catastrophic |

  **RETRACTED 2026-12-08, same day: the `retreat` result was VACUOUS and the duty cycle does not
  exist.** `retreat` read 39/50 against an identical 39/50 reference, and the reason is that the two
  runs were *the same computation*. A successful episode ends at task completion, before the arm
  ever retreats: mean retreat length is **4.1 steps in a success and 83.2 in a failure**, and
  `chunk_d` shows the high delay launched a chunk in only **6 of 50 episodes — 1 of the 39
  successes.** 38 of 39 were bit-identical to the reference.

  **Caught by a byte-identical video.** Two clips recorded for the website, `d700@none` and
  `d700@retreat` at seed 9000 ep0, had the same md5. Nothing in the numbers would have exposed
  this — 39/50 vs 39/50 with 1–1 discordant looks like a clean null, and a null is what the gate
  was written to reward.

  **The root cause is a share computed over the wrong population.** The 22.9% figure came from
  averaging phase durations over ALL episodes in `phase_delay.csv`, where failures run the full 280
  steps and a lost policy flails in "retreat" for ~83 of them. Over successes only, retreat is
  **5.0%** and usually zero. Every number built on 22.9% is void: the "28.7% tolerant", the "22.9%
  switchable duty cycle", and the **−3.9% SoC / −1.1% `E_succ`** valuation, which assumed a fifth of
  the episode ran at the slow state.

  **`analysis/phase_delay_grade.py` now has a G-0 exposure gate** that counts how many *successful*
  episodes ever launched a chunk at the high delay and marks a cell VACUOUS below half. **A gate
  that can pass because the treatment never applied is not a gate** — this is the second
  gate-design error of the day, after `phase_horizon_grade.py` read p≥0.05 as equivalence.

  **What actually survives, and it is a clean negative.**

  | phase at d=14 | share of a SUCCESS | exposed? | success | vs reference |
  |---|---|---|---|---|
  | *(none, reference)* | — | — | 39/50 (78%) | reference |
  | **place** | 8.2% | **39/50 — yes** | 26/50 (52%) | 13–0, **p=0.0002, worse** |
  | reach *(n=10 pilot)* | 73.9% | yes | 0/10 | catastrophic |
  | retreat | 5.0% | **1/39 — NO** | 39/50 (78%) | **vacuous, not tested** |
  | grasp, transport *(n=10)* | 5.0%, 2.2% | — | 9/10, 9/10 | too short to switch into (341, 154 ms vs a 441 ms settle) |

  **Duty cycle at n=50: 0%.** Including the n=10 pilots it is 7.2%, and both of those phases are
  shorter than a single clock transition. **So there is no usable phase-conditioned power
  controller on this task** — `reach` is three quarters of a successful episode and cannot tolerate
  delay, `place` resolves worse, and the only phases that might be free are too brief to switch
  into. Report this, not a 22.9% licence.

  **The two structural bounds below still hold and are unaffected** — they were measured
  independently of the phase result.

  1. **The arm is 71% of `E_succ`.** Every SoC saving is diluted 3.6× before it reaches the metric.
  2. **The hardware range is narrower than any licence.** The *entire* measured power table spans
     **L = 96.2–239.8 ms** with busy power 12.9–27.7 W.

  **State the bound and the two things that lift it; do not report this as "no knob couples".**

  ### Phase-conditioned chunk HORIZON: the last knob, and it is a negative (2026-12-08)

  `sim/run_phase_horizon.sh` → `analysis/phase_horizon_grade.py`. n=50, seed 9500, d=4, paired.
  T_a=40 during the named phase, T_a=20 elsewhere. The reference is static **T_a=20** because that is
  the measured `E_succ` optimum — beating T_a=10 would prove nothing already known.

  | hi-horizon phase | share of steps | success | J/step | `E_succ` | vs static T_a=20 |
  |---|---|---|---|---|---|
  | *(none, static 20)* | 0% | 39/50 (78%) | 0.4409 | **309 J** | reference |
  | retreat | 13.4% | 38/50 (76%) | 0.4369 | 326 J | 1–0, p=1.0000 |
  | **reach** | **53.7%** | **29/50 (58%)** | 0.4248 | 536 J | 15–5, **p=0.0414** |
  | *(all, static 40)* | 100% | 30/50 (60%) | 0.4110 | 503 J | 14–5, p=0.0636 |

  **G-3 FAIL: nothing beats static T_a=20. Pin the horizon; a dynamic one adds nothing.**

  **The informative part is WHY, and it closes the ramp-vs-lag door.** `reach` is the phase you would
  most want to coast through — 64% of the episode — and it is the one that **resolves worse** under a
  long horizon. It already could not tolerate a constant lag (0/10 at d=14,
  `sim/results/phase_delay.csv`). So reach refuses *both* forms of staleness, and the staleness
  split's ramp-≠-lag finding does **not** rescue it. The honest mechanism: **`reach` is
  closed-loop-critical**, which is what a phase that visually servos toward a target should be.
  `retreat` is free (1–0 discordant) but it is 13.4% of steps and buys nothing — `E_succ` still rises
  5.5% because success dipped two episodes.

  **Two caveats that limit how hard this can be pushed.**
  1. **The share moved under the knob.** `reach` was 64.2% of steps in the delay runs and **53.7%**
     here, because a long chunk changes reach's own duration. That is the feedback
     `run_phase_horizon.sh` declares it cannot control for (no dose — at T_a=40 a whole episode is
     two chunks, so any useful dose covers all of it). A FAIL therefore cannot fully separate "reach
     dislikes long chunks" from "long chunks keep the arm in reach"; the resolved direction holds
     either way.
  2. **`all` (static T_a=40) is 18 points down and does NOT resolve (p=0.0636).** At n=50 the Wilson
     half-width is ~14 points, so this is **underpowered, not equivalent.** The first version of this
     script's G-2 gate called it "free" on `p >= 0.05` alone and printed "no controller needed" —
     wrong, and corrected in place. **Non-inferiority needs the point estimate inside a stated margin
     as well as a non-significant test.** Recorded because the gate was pre-stated and still wrong:
     a pre-stated gate can encode a logical error, and being pre-stated does not launder it.

  **So T_a=20 static is the project's answer and its headline, and it is now HARDENED at n=100
  (2026-12-08).** `sim/results/ta_harden.csv` → `analysis/ta_harden.py`, d=4, paired within each
  seed:

  | seed | T_a=10 | T_a=20 | discordant | p |
  |---|---|---|---|---|
  | 5000 | 31/50 (62%) | 40/50 (80%) | 4–13 | 0.0490 |
  | 9500 | 32/50 (64%) | 39/50 (78%) | 4–11 | 0.1185 |
  | **pooled** | **63/100 (63%)** | **79/100 (79%)** | **8–24** | **0.0070** |

  **G-1 PASS** (direction replicates on a fresh 50 initial states, and the magnitudes nearly
  coincide: 62/64% against 80/78%). **G-2 PASS at p<0.01.**

  **Read the per-seed split before quoting the pooled number.** Seed 9500 alone is **unresolved**
  (p=0.1185) on a 14-point gap. So n=50 is underpowered for an effect this size and the original
  p=0.0490 was partly luck — the pooling is what resolves it. That is a useful calibration for every
  other n=50 cell in this repo, most of which are reported as "unresolved" and should be read as
  *underpowered*, not as *no effect*.

  Discordants pool across seeds because each seed is its own set of paired initial states; the
  pairing stays inside each seed and only the discordant counts combine. This is NOT 100 shared
  initial states.

  **On the pooled rates, `E_succ` is 484 J → 300 J, −38.0%** (both at `MAXN_gpu408
  trt_fp16_expert`), slightly less than the −41.4% computed from seed 5000 alone. **Quote −38%.**
  T_a=20 wins on accuracy AND on energy, so it is a strict improvement, not a trade — the only knob
  in the project of which that is true.

  ### H5 SURVIVES: delay tolerance is about coupling, not episode length (2026-12-09)

  `sim/run_gapfill.sh` → `analysis/overnight_gates.py`. The confound was that `libero_goal[5]`
  (pushing, −11.5 pts/tick) runs ~125 steps against `libero_spatial[0]`'s ~80, so accumulated
  staleness over a longer episode could have produced the slope by itself. `libero_10[3]` ("put the
  black bowl in the bottom drawer and close it") breaks the tie: **~360-step episodes, the longest
  in the project, with the object GRASPED and held throughout.** n=50/cell, seed 12000, T_a=20.

  | d | success | |
  |---|---|---|
  | 2 | 39/50 (78%) | |
  | 4 | 45/50 (90%) | |
  | 8 | 40/50 (80%) | **d=4→8 slope +2.5 pts/tick** (8–3, p=0.2266) |

  **+2.5 pts/tick at ~360 steps, against `libero_spatial[0]`'s 5.5 at ~80 steps.** The confound
  predicted the opposite: if accumulated staleness over a longer episode drove the slope, the
  4x-longer task should be STEEPER. It is **flatter**, and both are far from the pushing task's
  11.5. So **episode length is not the driver** — the length confound is refuted in the direction
  that matters — and H5 survives: delay tolerance tracks how continuously the task couples action
  error into object state. A grasped object is rigidly attached and forgiving; a pushed one is
  coupled only through contact and is not.

  **The spread, restated on the merged data (2026-12-09, merge 28806ce).** `libero_spatial[0]`'s
  slope is **5.5 pts/tick at n=50** from the 10-point curve, not the 2.5 at n=20 this section
  previously used — see the H1 correction below for why that curve was briefly mis-retracted. The
  ordering that carries H5 is unchanged and the gap narrows honestly:

  | task | coupling | slope (pts/tick) | n |
  |---|---|---|---|
  | `libero_object[0]` | easy grasp | 1.5 | 50 |
  | `libero_10[3]` | grasped, ~360 steps | 2.5 | 50 |
  | `libero_spatial[0]` | hard grasp | **5.5** | 50 |
  | `libero_goal[5]` | **no grasp, pushing** | **11.5** | 50 |

  Pushing is **6.0 steeper** than the steepest grasping task, not the 9.0 claimed earlier. Still
  the largest gap in the table and still resolved at p=0.0000, but quote 6.0.

  **Caveat to carry: the curve is non-monotone.** d=4 (90%) reads *above* d=2 (78%). Both n=50 with
  overlapping intervals, so it is consistent with noise, but it means the slope estimate rests on
  d=4 being the high point and should be quoted as "flat to d=8" rather than as a clean gradient.

  ### The compute-side ceiling is 3.1% of `E_succ`, now RESOLVED at n=100 (2026-12-09)

  The claim "no kernel is worth writing" was priced at **3.1% of `E_succ`** for free compute
  (L→0), and that price assumed **faster inference buys no success**. The d=0 vs d=2 cell was run
  to check exactly that assumption, and it does not settle it. Seed 11000, n=50 paired, T_a=20:
  **d=0 42/50 (84%) against d=2 38/50 (76%), 2–6 discordant, p=0.2891.**

  The pre-stated gate reads that as PASS, and it is satisfied as written. **But the point estimate
  is +8.0 points for d=0, and this project measured its own resolution floor at n=50** — a
  14-point gap went unresolved there (`analysis/ta_harden.py`, p=0.1185) and resolved only at
  n=100. So p=0.2891 on 8 points means *underpowered*, and taking the PASS at face value would be
  the precise error the B4 audit exists to catch. Both branches priced at the operating point:

  | | free compute (L→0, reaching d=1) is worth |
  |---|---|
  | +8 points is noise | **−2.3%** of `E_succ` |
  | +8 points is real | **−22.0%** of `E_succ` |

  **RESOLVED by a second seed. The +8 points was noise.** `sim/run_d0_seed2.sh`, seed 14000, n=50
  paired, came back **−4 points** (45/50 at d=2 against 43/50 at d=0, 3–1, p=0.6250), the opposite
  direction. Pooled over 200 paired episodes:

  | | pooled | 95% Wilson |
  |---|---|---|
  | d=0 | 85/100 (85%) | [76.7, 90.7] |
  | d=2 | 83/100 (83%) | [74.5, 89.1] |

  **5–7 discordant, exact p=0.7744, delta +2.0 points.** So **d=2 sits at the accuracy ceiling** and
  faster inference buys **energy only**. Re-priced on the pooled 83% rate:

  | scenario | L | `E_succ` | vs now |
  |---|---|---|---|
  | now, `MAXN_gpu408 trt_fp16_expert` | 178.2 ms | 268 J | — |
  | int8 on the action expert only (−24% of L) | 135.4 ms | 266 J | **−0.7%** |
  | int8 everywhere, perfect 2× pipeline | 89.1 ms | 264 J | **−1.5%** |
  | **free compute, L→0** | 0 ms | 260 J | **−3.1%** |

  **3.1% is the hard ceiling on everything compute-side** — kernels, quantization, sparsity, a
  faster engine — because the board still draws `P_idle` = 7.62 W for the whole 50 ms control
  period and the arm is ~77% of `E_succ`. With the success term now measured at zero, that 3.1% is
  the *whole* budget rather than one term of it.

  **So "do not write a sparsity or int8 kernel" is defensible**, and for a better reason than
  difficulty: the only hardware pattern Orin accelerates is 2:4 structured, which cuSPARSELt and
  TensorRT already implement and which **fails on accuracy here**; and the TensorRT path we have
  covers only the action expert, a mean **23.7%** of latency, with the VLM prefix (~76%) already in
  bf16.

  ### H1 has no support on EITHER axis: the decoupling gap is +0.0% (2026-12-09)

  The phase axis was already closed (duty cycle **0.0%** at n=50 after the exposure gate). The
  delay/power axis is now closed too, and getting there took two retractions of my own.

  | claim | basis | status |
  |---|---|---|
  | +0.4% | the 10-point curve, n=50, shared states — **REAL, found on `mikul/robotwin`** | defensible |
  | +48.9% | success pooled ACROSS FILES (80% at d=2 from n=20 here, 65% at d=4 from n=170 there) | **artifact, retracted** |
  | **+0.0%** | `sim/run_h1_confirm.sh`: both arms n=50, ONE seed, SHARED initial states, paired | **the defensible number** |

  Measured: **d=2 36/50 (72%) against d=4 38/50 (76%), 4–2 discordant, p=0.6875** — d=2 is four
  points *below* d=4 and the contrast does not resolve. Plumbing verified before interpreting, per
  the pre-stated gate: `delay_ms` 100 vs 200, `mean_staleness` 6.42 vs 8.40, `chunk_d` uniformly 2
  and 4, `stall_steps` 2.0 vs 4.0. On those rates **the per-chunk optimum and the per-success
  optimum are the same state** (`MAXN_gpu408`), so there is nothing for joint tuning to recover.

  **THE RULE THIS COST, now enforced in `e_succ_frontier.py`: a success-vs-delay curve may only be
  built from cells sharing a seed, a horizon, a schedule and their initial states.** Pooling across
  files manufactures a gradient, and `SUCCESS_POOLED_RETRACTED` is kept beside the real curve so
  the artifact cannot be reintroduced.

  **CORRECTION 2026-12-09 (merge 28806ce), and this one is my error in the OTHER direction.** I
  marked the +0.4% "reproduces from no CSV" after auditing every file on `main`. It was never on
  `main`: it is **500 episodes on the unmerged `mikul/robotwin` branch** —
  `hw_sweep.csv` (d=2,3,4,5), `hw_sweep_d67.csv` (d=6,7), `boundary_sweep.csv` (d=8,10,12,14),
  one task, one config, **the same 50 initial states in every cell**, and every value matches the
  table I retracted exactly:

  | d | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 10 | 12 | 14 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | success | 76% | 74% | 74% | 62% | 60% | 54% | 52% | 44% | 22% | 4% |

  **So this project DOES have a properly paired 10-point success-vs-delay curve** — the thing the
  retraction note said it lacked, and the thing ActTune reports none of. `h1_confirm.csv` (72%/76%
  at d=2/d=4, independent 50 states) lands inside its Wilson intervals, which makes it a
  replication rather than a conflict.

  **The lesson is the mirror image of the first one: an audit scoped to one branch cannot conclude
  that data does not exist, only that it is not where it looked.** Both of my H1 numbers were
  wrong about provenance in opposite directions, and the verdict survives both corrections —
  +0.4% and +0.0% are the same answer, which is *negligible*.

  **One line in `e_succ_frontier.py` now reads as H1 support and should not.** With the real curve
  restored it reports four distinct winning states across K. But those states differ in `E_succ`
  by 7% (355→380 J) and trade between d=2 and d=4, whose success differs by **2 points at n=50**
  against a ~14-point resolution floor. That is the optimizer breaking ties inside the noise band,
  not a measured coupling. Quote the paired measurement, not the argmax.

  ### K IS A FLOOR, NOT A DIAL — and that now holds across two policy families (merge 28806ce)

  **The question (Wan, Dec 3):** every K result here came from SmolVLA, a *flow-matching* policy on
  LIBERO. Flow matching is built to work at few steps, so "K is degenerate" could have been a
  property of that choice rather than of chunked control. A *diffusion* policy trained with DDPM at
  100 steps on a different benchmark is the control, and it now exists — `robotwin/`, Shawn's RunPod
  run, Diffusion Policy on RoboTwin, 52 episodes per cell on **shared scenes**:

  | K | Handover Mic | Beat Block Hammer |
  |---|---|---|
  | 1 | 0/52 (0%) | 1/52 (2%) |
  | 2 | 0/52 (0%) | 0/52 (0%) |
  | 3 | 22/52 (42%) | not run |
  | 4 | 16/52 (31%), 21/52 (40%) | 6/52 (12%) |
  | 10 | 20/52 (38%) | 10/52 (19%) |
  | 100 (native DDPM) | 20/52 (38%) | 9/52 (17%) |

  **Success is ~0 below K=3 and flat within noise from K=3 to K=100, on both tasks.** So the
  structure is a **floor**, not a tradeoff:

  | | policy | sampler | benchmark | floor |
  |---|---|---|---|---|
  | this repo | SmolVLA | flow matching | LIBERO | **K=1** |
  | `robotwin/` | Diffusion Policy | DDPM→DDIM | RoboTwin | **K=3** |

  **The floor's LOCATION is sampler-specific; its EXISTENCE is not.** In neither case does spending
  more integration steps buy success, so there is no accuracy/latency tradeoff for the energy model
  to exploit. That is the cross-architecture evidence the LIBERO-only result could not supply, and
  it is the strongest form the "K is degenerate" claim can take.

  **State it at this strength and no stronger.** The SmolVLA "K=10 is worse by 20–34 points" result
  is an RTC interaction (see below), so the shared, defensible claim is *above its floor, K buys
  nothing* — not *more steps hurt*.

  **A methodological point worth carrying.** DP pins diffusers 0.11.1, which spaces DDIM steps
  "leading": K=1 ran a single step at t=0 and K=2 started at t=50, so **the sampler never started
  from the noise level the model expects.** With `DP_TRAILING=1` every K starts at t=99; K=1 and K=2
  still fail, so the floor is real and not an artifact. **This is the same failure shape as the
  phase-conditioned delay retraction — a treatment that did not actually apply.** A K=1 number taken
  under leading spacing would have measured the bug.

  **What RoboTwin cannot yet contribute.** There is no latency or power per K on the Jetson boards
  for this policy, so these cells are a success-vs-K curve with **no energy axis**. They support
  "K is degenerate"; they contribute no joules to `E_succ`.

  ### RETRACTED as a policy property: the K harm is an RTC INTERACTION (2026-12-09)

  `sim/run_multimodal.sh` → `analysis/multimodal.py`. `libero_10[8]` "put both moka pots on the
  stove" has **two identical interchangeable targets**, which is the condition a short sampler
  should fail at: too few integration steps average a multimodal action distribution and command
  the gap between the modes. `libero_10[3]` ("bowl in the drawer, then close it") is the
  **one-object control** — equally long-horizon and multi-stage, no symmetry. d=2 pinned, n=50
  paired per cell, seed 12000.

  | cell | K=1 | K=10 | Δ | paired |
  |---|---|---|---|---|
  | task 8, T_a=20 | 34/50 (68%) | 17/50 (34%) | **−34.0** | 19–2, **p=0.0002** |
  | task 8, T_a=10 | 30/50 (60%) | 18/50 (36%) | **−24.0** | 17–5, **p=0.0169** |
  | task 3 (control), T_a=20 | 39/50 (78%) | 26/50 (52%) | **−26.0** | 17–4, **p=0.0072** |

  **The checkpoint SHIPS `num_steps=10`.** Our harness defaults to `--k 1`, so the project has been
  running off the designed configuration the whole time — and the designed configuration is the one
  that loses, by a margin that resolves in all three cells. This replicates the earlier
  `libero_spatial[0]` note that "K=1 is cheapest *and* best", which was n=10 and unresolved.

  **G-1 FAIL, and it is a far stronger negative than the old one.** K is not flat on a task built
  to suit it; it is actively harmful. So K costs **2.1× latency (L_med 309.8 → 784.3 ms)** and
  *returns negative accuracy*.

  **G-2 INCONCLUSIVE, and that is the informative part.** The one-object control loses **26.0
  points** too, and the 8.0-point difference against the symmetric task sits well inside the
  14-point n=50 band. **So the harm is not about multimodality** — it happens with no
  interchangeable targets at all. Whatever multi-step sampling is doing wrong here, it is doing it
  generally, which is why the pending RTC control matters more than the symmetry question did.

  **G-3 FAIL: the T_a optimum does NOT move with task structure.** T_a=20 stays ahead of T_a=10
  (+8.0 pts, p=0.5034, unresolved) even across a hard subgoal boundary, where committing 20 actions
  must straddle release → reach-the-second-pot. Good for the recommendation — **T_a=20 looks
  task-independent, so the −38% headline generalises** — and bad for H1's "optimal (K, T_a, S)
  differs across phases" claim, which now has no support in the horizon knob either.

  **G-4: no interaction.** K harms about equally at both horizons, so the two knobs are separable.

  **THE CONTROL CAME BACK AND THE GAP COLLAPSES. `sim/run_k_rtc_control.sh`, same task, same seed,
  n=50 paired, `--rtc off`:**

  | | K=1 | K=10 | Δ | paired |
  |---|---|---|---|---|
  | RTC **guided** | 34/50 (68%) | 17/50 (34%) | −34.0 | 19–2, p=0.0002 |
  | RTC **off** | 20/50 (40%) | 16/50 (32%) | **−8.0** | 15–11, **p=0.5572** |

  **So "more denoising steps hurt" is RETRACTED as a property of the policy.** Without guidance the
  K effect is 8 points and does not resolve. The 20–34 point harm is an interaction between
  **lerobot's** RTC guidance (`lerobot.policies.rtc`) and multi-step sampling — guidance is applied
  at each integration step, and L_med confirms the pressure scales with it (K=10: 570.6 ms unguided
  against 738.1 ms guided).

  **Read the same data the other way and it becomes the most useful result of the day — what
  guidance is WORTH, per step count:**

  | | RTC off | RTC guided | guidance buys | paired |
  |---|---|---|---|---|
  | **K=1** | 20/50 (40%) | 34/50 (68%) | **+28.0** | 6–20, **p=0.0094** |
  | **K=10** | 16/50 (32%) | 17/50 (34%) | **+2.0** | 9–10, p=1.0000 |

  **RTC guidance is a large resolved positive at one integration step and worth nothing at ten.**
  At +28 points it is the single biggest positive effect measured anywhere in this project — larger
  than the `T_a` headline — and it only works at low step counts.

  **What this does to the project's K claims.** Every K cell in this repo was measured under
  `--rtc guided`, so **"K is degenerate" must be re-read as "K is untested under a sampler that
  works at that step count"**. The operating point is unaffected and better justified than before:
  **K=1 with RTC guided is the best configuration measured (68%)**, beating K=1 unguided by 28
  points and K=10 either way by 34. What changed is the reason — guidance stops working as steps
  increase, not that the policy prefers one step.

  Verified before interpreting: the flag reaches the sampler on both paths (L_med 304.3 → 570.6 ms
  unguided, 309.7 → 738.1 ms guided) and no episode terminates early (failures all at
  `max_steps=602`, successes ~380).

  ### Delay intolerance is NOT about grasp precision (2026-12-08). Hypothesis refuted.

  `sim/run_push_task.sh` → `analysis/push_task.py`. `libero_goal[5]`, *"push the plate to the front
  of the stove"* — the only **non-prehensile** task in the suites we have: no grasp, no instant
  where millimetre precision gates success. n=50/cell, seed 11000, T_a=20, paired.

  | d | ms | success | vs previous d |
  |---|---|---|---|
  | 2 | 100 | 42/50 (84%) | — |
  | 4 | 200 | 35/50 (70%) | 10–3, p=0.0923 (underpowered, not null) |
  | 8 | 400 | 12/50 (24%) | 24–1, **p=0.0000** |
  | 12 | 600 | 0/50 (0%) | 12–0, **p=0.0005** |

  **The prediction was that a task with no grasp would be FLATTER. It is 2.1× STEEPER.**

  | task | grasp | d=4→8 slope |
  |---|---|---|
  | `libero_object[0]` | easy | **−1.5** pts/tick |
  | `libero_spatial[0]` | hard | **−5.5** pts/tick |
  | **`libero_goal[5]`** | **none** | **−11.5** pts/tick |

  Well outside the ±3.5 pts/tick noise band at n=50, and the d=4→8 step is resolved at p=0.0000.
  **So grasp precision is not the mechanism, and the hypothesis stated earlier this session is
  dead.**

  **A better candidate, consistent with all three tasks and NOT YET TESTED: delay tolerance tracks
  how continuously the task couples action error into object state.** Once an object is *grasped*
  it is rigidly attached — stale actions move arm and object together and the relative pose
  survives, so only grasp and release are precision-critical instants. A *pushed* object is coupled
  only through contact, continuously: every stale action displaces it wrongly, nothing re-attaches
  it, and there is no re-grasp to recover. That orders the three tasks correctly (held-most-of-
  episode 1.5 → precise-placement 5.5 → never-held 11.5). **Label it a hypothesis; one experiment
  that would separate it from an episode-length confound is a long-horizon grasping task, where
  episodes are long but the object is held throughout.**

  **Confound to state: the pushing task runs ~125 steps against `spatial[0]`'s ~80.** More steps is
  more chunks is more accumulated staleness, so length alone could produce some of the slope. It
  cannot easily produce 2.1×, but it is not ruled out.

  **The practical consequence, CORRECTED 2026-12-09.** This first read "the optimum here is d=2,
  earlier than `spatial[0]`'s d=4, so a non-prehensile task buys less latency budget". Both halves
  moved: the arm constants were spatial[0]'s applied to a different task (188.3 J / 132.9 steps is
  correct here, not 125 / 80), so d=2 prices at **362 J not 270 J**; and once the frontier's
  unverifiable success curve was replaced, **`spatial[0]`'s optimum moved to d=2 as well**. Both
  tasks want the fastest state, so the "earlier optimum" claim is **withdrawn**. What survives is
  the slope, which is G-2's finding and does not depend on either constant.

  **What this does to B3.** It strengthens the claim it was meant to test. Delay tolerance now
  spans **1.5 to 11.5 pts/tick — 7.7× across three tasks**, with the extremes resolved rather than
  inferred from an IQR in which 0 of 10 slopes resolved. *"The value of power tuning is set by the
  task's delay tolerance, which varies ~8×"* is better supported than before; what is gone is the
  tidy explanation for *why*.

  **Knob hunt closed. Five algorithmic knobs tested, one works and it is not a dial:** K degenerate;
  sparsity a cliff with no compute saving below it; quantization free to 6 bits with no measured
  saving and a cliff at 4; GLUESTICK rank dead at every affordable rank; chunk horizon a **resolved
  static win** and a failed controller. The power state couples by phase but is worth −1.1% of
  `E_succ`. **84% of per-step energy at T_a=40 is the board sitting idle**, and `P_idle` was measured
  insensitive to every clock knob (P1 G2, 7.7–9.8 W), so the remaining headroom is behind a knob
  nobody has found.

  **Closed, do not re-open:** every CPU knob (clock, governor, cores-online, power gating). The rail
  is 17.1 W capable, inference uses 11% of it, and idle sits at **exactly one INA3221 LSB (242 mW at
  12.12 V; current quantises to 20 mA)** — so offlining pushes it below the instrument floor and
  reads 0. **Do not read the per-core-count cells as levels**: every sample is 0 or 242 mW, and the
  8-core cell's 8.1 mW mean with sd 44.3 is exactly *one* of 30 samples crossing the threshold
  (predicted sd 44.3, matching to 0.1 mW). The real 12→8 change is bounded by half an LSB and could
  be ~2 mW. That bounds the whole knob at [0, 242] mW = ≤1.5% of SoC energy, ≈0.4% of `E_succ`:
  closed on the bound, and no better instrument changes the decision. Quote idle CPU as "≤1 LSB", never as a
  precise 242 mW. C7/CC7 already collects the
  gain); delay-tolerance knobs past d=10 (RTC guidance, 5 cells at d=14/20, all 0/10); resolution,
  cameras and VLM depth (0/10 each **at d=0**); per-phase power switching (441-1359 ms stabilisation
  against 230-250 ms phases); and `bench/emc_probe.sh`, which wrote to the wrong sysfs node and is
  why the overnight EMC cap never applied.

**The policy changes too.** Sim runs `HuggingFaceVLA/smolvla_libero` (SmolVLA fine-tuned on
LIBERO), not a diffusion policy. K survives the change — it becomes `num_steps`, the flow-matching
integration count — and T_a becomes `n_action_steps`, now a 1–50 knob. Both are inference-time
settings, so one checkpoint covers the whole grid with no retraining.

That swap is also the best lead on coupling. A diffusion UNet is homogeneous, so K scales every kind
of work at once and the optimal clock barely moves — which is exactly the 1.0% we measured. SmolVLA
is a 500M VLM prefix (once per chunk, memory-bandwidth-bound) plus a small action expert (run K
times, compute-bound), so **K scales only the compute-bound half**. Memory-bound and compute-bound
work have different optimal clock/EMC points. Prefix-cache reuse is the complementary knob, moving
only the memory-bound half. That pair is the current best candidate for a real decoupling gap. It is
a hypothesis about mechanism, not a result.

**Immediate work:** see [`docs/libero_plan.md`](docs/libero_plan.md) for the design and
[`sim/README.md`](sim/README.md) for the commands. The environment stands up on macOS/arm64 and
renders offscreen. The gate before anything else:

> **G7 (knob slope).** Sweep K ∈ {1, 2, 4, 8, 10} at fixed T_a, ≥50 episodes each, on a stock LIBERO
> task. Pass if online success is monotone in K with non-overlapping 95% Wilson intervals at the
> endpoints. Checked by `analysis/libero_gate.py`.

G7 is the sim form of the failure that killed P2: there, the proxy was flat in K; here, the risk is a
task so easy every K succeeds. Nothing in the controller is worth rebuilding until G7 passes **and**
a knob pair shows a decoupling gap bigger than the measurement floor.

Two scheduling notes that bite. LIBERO runs at **20 Hz**, so `dt = 50 ms`, not 33.3 — every deadline
and staleness number has to be recomputed in those units. And at the checkpoint's `chunk_size` of 50
the chunk deadline is 2500 ms, which nothing can miss; T_a must be driven down (4 → 200 ms, 2 → 100
ms) or the deadline stops binding and the flat result reappears in a new environment.

---

## Hardware

Two boards. **Their rows must never be pooled** — `p_mw` comes off a different rail on each
(`AGX_MODULE` is the module only; `VDD_IN` is the whole carrier board), so the watts are not
comparable even at identical tag, K and T_a.

| | AGX Orin 64 GB | Orin Nano 8 GB (Super) |
|---|---|---|
| `board` column | `agx_orin` | `orin_nano` |
| Stack | JetPack 6.0 / L4T R36.3, CUDA 12.2 | torch 2.11 + TRT 10.3 in `/data/venvs/loopwatt` |
| tegrastats rail | `AGX_MODULE` (module only, omits the 0x41 rail) | `VDD_IN` (whole carrier board) |
| Rail decomposition | `VDD_GPU_SOC` / `VDD_CPU_CV` split | **impossible** — one `VDD_CPU_GPU_CV` rail |
| Power modes | 0 `MAXN` (GPU cap 1300.5), 1 `MODE_15W` (408), 2 `MODE_30W` (612), 3 `MODE_50W` (816) | 2 `MAXN_SUPER` |
| GPU clocks swept | 306–1300 MHz | 306–1020 MHz, 8 steps |
| SmolVLA | `results/smolvla_feasibility.csv` | `results/smolvla_feasibility_nano.csv`, 240 rows, 3 reps |
| Status | **Borrowed** | Shawn's; second user `rebekahwang` logged in, hold `/tmp/lw_gpu.lock` |

Because `AGX_MODULE` undercounts the AGX and `VDD_IN` overcounts the Nano, a cross-board
inequality is safe in exactly one direction: `Nano_whole < AGX_partial ≤ AGX_whole`. That licenses
"the Nano reaches a lower E_succ, and the true gap is larger than measured" and nothing more — no
ratio, no percentage. See `docs/nano_results.md`.

Arm: SO-100 follower + leader, Feetech STS3215 ids 1–6, calibrations `my_follower` / `my_leader`.
Cameras `front` (overhead) and `wrist`, MJPG 640×480 @ 30 fps, addressed by `/dev/v4l/by-id/` path,
exposure and white balance locked by `robot/camsettings.sh`.

### Rules for the boards

- **The AGX is borrowed.** No `apt upgrade`, no reflashing, no tokens left on disk. Always restore it
  on exit — MAXN, clocks unpinned, EMC unlocked, fan back to `nvfancontrol`. `bench/run_grid.sh`
  traps `EXIT INT TERM HUP` to do this; any new long-running board script must do the same. `HUP`
  matters: an unattended run must restore the board if the SSH session drops.
- **Two Python environments on the AGX, both required.** `~/lerobot/.venv` (3.12, CPU-only torch) for
  recording and teleop; `~/lw310` (3.10, NVIDIA JetPack GPU torch) for `bench/` and inference. The
  split exists because NVIDIA's GPU wheel for JetPack 6.0 is 3.10-only and LeRobot needs 3.12. See
  [`jetson/README.md`](jetson/README.md) before touching either.
- **Hold `/tmp/lw_gpu.lock` for anything that loads the GPU.** A benchmark and a probe running
  concurrently silently contaminated a grid point once (`grid_defects.py`, defect 2). If you add a
  script that runs a GPU workload, it takes the lock.
- **Never trust that a power-state write took effect.** Verify it read back, and prefer an acceptance
  test stated in advance: a capped point counts as different from its uncapped twin only if it
  differs by more than the replicate scatter. An EMC sweep once produced 108 cells that were within
  0.3% of their controls because the cap never applied (`grid_defects.py`, defect 1).

---

## Data and results

### Experiment index — claim → data → grader

**Every claim in this file regenerates from one row of this table.** Run the grader; don't trust the
prose. `sim/results/*.csv` are LIBERO rollouts (one row per episode); `results/*.csv` are board
measurements. All sim CSVs are `libero_spatial[0]` unless the suite column says otherwise, which is
bottleneck **B3**.

| claim | runner | data (rows) | grader |
|---|---|---|---|
| **the 10-point delay curve** d=2..14, n=50, shared states | `sim/run_hw_sweep.sh`, `sim/run_boundary_sweep.sh` | `sim/results/hw_sweep.csv` (200), `hw_sweep_d67.csv` (100), `boundary_sweep.csv` (200) | `analysis/e_succ_frontier.py` |
| hardware state → delay step → energy per success | `sim/hw_table.py` | `results/smolvla_hw_table.csv` (48), `results/hw_energy_join.csv` (11) | `analysis/hw_energy_join.py`, `analysis/staleness_join.py` |
| **K is a floor, not a dial** — DP on RoboTwin, 2 tasks, 52 eps/cell | `robotwin/runpod/scripts/bbh_k10_native.sh` | `robotwin/runpod/results/status_*.txt`; per-episode logs on HF | table in `robotwin/README.md` |
| **T_a=20 is the headline, −38% `E_succ`** | `sim/run_staleness_split.sh` | `staleness_split.csv` (450, seed 5000) + `ta_harden.csv` (50, seed 9500) + `phase_horizon.csv` | **`analysis/ta_harden.py`** ← start here |
| the ramp-vs-lag split (d and T_a are not interchangeable) | `sim/run_staleness_split.sh` | `staleness_split.csv` (450) | `analysis/staleness_split.py` |
| T_a sweep, does the horizon move the power optimum | `sim/run_chunk_sweep.sh` | `chunk_sweep.csv` (200, seed 4000) | `analysis/chunk_sweep.py` |
| sparsity + quantization are cliffs, not dials | `sim/run_compress_screen.sh` | `compress_screen.csv` (200, seed 6000) | `analysis/compress_screen.py` |
| GLUESTICK rank sweep (self-consistency ≠ success) | `sim/run_gluestick_sweep.sh` | `gluestick_sweep.csv` (120, seed 7000) | `analysis/gluestick_sweep.py` |
| **B3: delay tolerance across 10 tasks** | `sim/run_task_distribution.sh` | `task_distribution.csv` (400, tasks 0–9, seed 8000) | `analysis/task_distribution.py` |
| delay intolerance is NOT grasp precision | `sim/run_push_task.sh` | `push_task.csv` (200, `goal[5]`, seed 11000) | `analysis/push_task.py` |
| second task sanity (`object[0]`) | `sim/run_second_task.sh` | `second_task.csv` (200, seed 3000) | — (read via `task_distribution.py` refs) |
| phase-conditioned delay — **RETRACTED, vacuous** | `sim/run_phase_delay.sh` | `phase_delay.csv` (60) + `phase_retreat.csv` (150, seed 9000) | **`analysis/phase_delay_grade.py`** (has the G-0 exposure gate) |
| phase-conditioned horizon — negative | `sim/run_phase_horizon.sh` | `phase_horizon.csv` (200, seed 9500) | `analysis/phase_horizon_grade.py` |
| the operating point / `E_succ` frontier | `bench/run_grid.sh`, `bench/run_rail_grid.sh` | `results/smolvla_feasibility.csv` (125) | `analysis/e_succ_frontier.py`, `analysis/slack_value.py` |
| ActTune's latency budget, priced | — | `results/smolvla_feasibility.csv` | `analysis/acttune_budget.py` |
| the Nano's own operating point | `jetson/nano_overnight.sh` (chains all phases) | `results/smolvla_feasibility_nano.csv` (240), `results/rail_split_nano_steady.csv` (24) | `analysis/nano_operating_point.py` |
| P1 hardware grid (diffusion policy, pre-pivot) | `bench/run_overnight.sh` | `results/chunk_bench.csv` (1238) | `analysis/grid_report.py` + **`analysis/grid_defects.py`** |
| **every figure in the final paper** | — | all of the above | **`analysis/make_figures.py`** (plots) + `sim/make_poster_figure.py --settle 0` (task renders) |
| website clips | `sim/record_videos.sh` | `website_videos.csv` (6) → `sim/out/videos/website/` | — |

**Shared helpers, use rather than re-implement:** `analysis/stats.py` (`mcnemar`, `wilson` — the
only copies; seven duplicates were consolidated after proving byte-identical output),
`analysis/e_succ_frontier.py` (arm-energy constants `E_ARM_OK_J`, `E_ARM_FAIL_J`, `STEPS_OK`,
`STEPS_FAIL`), `analysis/slack_value.py::cells` (reads the power table), `analysis/grid_defects.py`
(board filtering and the three declared defects).

**Dead weight, do not build on:** `fp16_check.csv` is **empty** (0 rows). `async_check.csv`,
`seedcheck_1.csv`, `seedcheck_2.csv` (3 rows each) and `knob_screen.csv` (9) are pilots superseded by
the 200-row sweeps. `aligned_hold.csv` (40) and `video_runs.csv` (10) have no grader. Keep or delete,
but do not cite.


- **Datasets and checkpoints live on the Hugging Face Hub under the private `loopwatt` org, never in
  git.** They are private because people move through the background of the overhead camera.
- Small result CSVs are committed. Large raw traces go in `results/raw/` (git-ignored).
- **Every row carries its provenance**: `board`, engine, precision, power-state tag, K, T_a, horizon,
  crop, power source, temperature. That is what lets rows from different sessions share one file.
- **Power-state tags are `<mode>_gpu<MHz>`** — `MODE_50W_gpu612`, `MAXN_gpumax`, `MAXN_SUPER_gpu408`.
- **Filter by `board` in any analysis that reads `chunk_bench.csv`.** Use
  `grid_defects.select_board` / `select_board_df`; do not re-implement the rule. Note that
  `MAXN_SUPER_*` matches `^MAXN`, so an unfiltered "live state" regex adopts Nano rows as AGX states —
  this actually happened and is documented as defect 3.
- **Known data defects are declared in `analysis/grid_defects.py`, not fixed by editing raw CSVs.**
  Raw measurements stay as recorded; the exclusion and its reasoning live in code where they are
  reviewable. Add new defects there.
- `bench/backfill_board.py` is the template for migrating a results CSV: infer, **cross-check against
  independent signals, refuse to write on disagreement**, keep a backup, stay idempotent.

---

## Analysis discipline

These are not style preferences. Each one is here because its absence cost us a result.

- **Recompute, don't inherit.** Numbers come from the committed CSVs, not from the last write-up.
  Three P2 figures did not survive the first real audit.
- **A difference with no error bar is not a finding.** Compare every effect against the replicate
  scatter (0.024 W median on the AGX). The Orin Nano **Diffusion Policy** grid still has no
  replicates — one run per cell — so its argmin margins (0.001–0.132 W) are suggestive, not
  established. The Nano **SmolVLA** grid has 3 replicates per cell as of Dec 10, and one cell
  (`gpu306`, 22.8 ms spread) fails the 15 ms scatter floor and is refused by the grader. Note the
  Nano's steady-state rails carry sd ≈ 1.1 W against a 4–6 W busy−idle delta, about fifty times
  looser than the AGX, because the load is real inference with its own duty cycle inside the
  window — so Nano removable-energy figures are intervals, never point estimates.
- **Say what a metric compares against and what it structurally cannot see**, before quoting a value.
  `e_joint` compares the policy against *itself* at high K, so it measures self-consistency and
  cannot tell a good action from a confident wrong one. `e_gt` compares against the human's recorded
  action, which is better, but it is teacher-forced and resets every frame, so it cannot see
  compounding. Neither can see closed-loop outcome.
- **Separate measured from inferred.** "Held-out error is 4.73× training" is measured. "Dataset size
  is the constraint" is an inference with named alternatives (coverage, capacity, an unobserved
  latent). State the alternatives and the one experiment that separates them.
- **Never quote a training-split number as if it were held-out.** This is how retraction 1 and 2
  happened.
- **State the acceptance gate before running the experiment.** A gate written afterwards is a
  rationalisation. "Ten trials; the gate is the 70–85% band" is a gate; "see if it improves" is not.
- **Report n and an interval on every rate.** At n=20 a 95% Wilson interval is ±20–25 points; most
  comparisons we want are not separable at that n, and saying so is part of the result.

---

## Code

### Where the code lives

| directory | what it is | entry point |
|---|---|---|
| `sim/` | LIBERO rollouts. **`libero_rollout.py` is the single harness** every sim result comes from — compression, delay, horizon, phases, video, all flags on one script. `run_*.sh` are thin pre-stated-gate wrappers around it. | `sim/libero_rollout.py --help` |
| `analysis/` | Graders. One script per claim, stdlib-only, each with a docstring saying what it compares against and what it cannot see. | the table above |
| `bench/` | On-board measurement (AGX/Nano): latency, power rails, clocks. Needs the board and `/tmp/lw_gpu.lock`. | `bench/run_grid.sh` |
| `results/` | Board measurements (committed, small). | `smolvla_feasibility.csv`, `smolvla_feasibility_nano.csv`, `rail_split_nano_steady.csv` |
| `sim/results/` | Rollout CSVs, one row per episode (committed). | — |
| `export/`, `runtime/`, `jetson/` | TensorRT export and the ONNX/TRT runtime path for the P1 diffusion policy. **Pre-pivot**; not on the SmolVLA path. | `export/` |
| `robot/` | SO-100 hardware: follower config, calibration, teleop capture. **Pre-pivot.** | — |
| `../LoopWatt-documentation/` | The LaTeX write-ups (`proposal/`, `p1-progress/`, `p2-wan-update/`, `p3-evaluation/`). **Hypothesis numbering is the proposal's**, not P2's. | `proposal/proposal.tex` |

**The one file to read first is `sim/libero_rollout.py`.** Its `act()` docstring records the RTC
prefix-slicing trap (a per-phase horizon must slice the prefix at the horizon the *previous* chunk
ran at), and its dtype block records why half precision goes through `torch.autocast` rather than a
weight cast.


The repo's existing style is good; match it rather than inventing a new one.

- **Every number in a report regenerates from `analysis/`.** If a figure cannot be reproduced by
  running a script against a committed CSV, it does not go in a document.
- **Docstrings explain *why*, not *what*.** The valuable ones here record a decision and the trap it
  avoids — see `analysis/stale_sweep.py` (why both errors share one reference),
  `jetson/README.md` (why pip's OpenCV and not JetPack's), `robot/so_follower_load.py` (why `name` is
  deliberately not overridden). Keep that standard.
- **Lean over clever, and lean over complete.** Prefer stdlib; the boards have constrained
  environments and the workstation's default `python3` has no numpy. Don't add a dependency for one
  function. Don't build configurability nobody asked for.
- **Scripts take arguments, not edits.** Anything someone would want to change twice is a flag with a
  sensible default.
- **Fail loudly on an ambiguous state.** `select_board` raises on an unknown board rather than
  returning an empty frame, because empty reads downstream as "no feasible configuration".
  `chunk_bench.py` refuses to append when the header does not match, because a silent column shift
  corrupts the whole file.
- **Comment the pin, not the obvious.** The LeRobot commit pin `53feaef3`, the diffusers 0.33.1 pin,
  the Python 3.10 patch — each has a reason recorded next to it. New pins get the same.

### Git

- Commit messages are lowercase-area-prefixed and say what changed and why it matters:
  `robot: do not override \`name\`, it is where calibration lives`. Match that.
- Small CSVs are committed with the code that produced them, in the same commit.
- Don't commit or push unless asked.
