# Experiment registry — models, seeds, and compression settings

**Last updated 2026-12-08.** Written for Shawn, who is standing up the new sim environment and needs
to know exactly what we ran, on what, with which seeds, so results can be compared or reproduced
without reading the whole repo.

Everything below is read off the result CSVs, not from memory. Where a run is still in flight it
says so.

---

## 1. Models

**We trained nothing in the LIBERO phase of this project.** Every model is either a public
checkpoint or a *deterministic transformation* of one, computed at load time. That matters for
reproducibility: there is no artifact to lose.

| role | exact identifier | size | notes |
|---|---|---|---|
| **the policy** (all sim results) | `HuggingFaceVLA/smolvla_libero` | 605M params, **1162 MB** bf16 | SmolVLA. 526 prunable `nn.Linear` layers, 509M weights = 84% of the model |
| VLM backbone, pulled by the above | `HuggingFaceTB/SmolVLM2-500M-Instruct` | — | loaded automatically; the ~288 ms prefix is this encoder |
| LIBERO demos (test 1 only) | `yifengzhu-hf/LIBERO-datasets`, two `libero_10` files | 3.3 GB on disk | fetched **unauthenticated** (`token=False`); `sim/datasets/` is gitignored |

Checkpoint defaults we do **not** change: `chunk_size=50`, `res=512`, both cameras, `vlm_layers=16`,
`dtype=float32` on MPS.

### Earlier, physical-rig models (not used by anything current)

`loopwatt/loopwatt_peg_act`, `loopwatt/loopwatt_peg_diffusion`, `loopwatt/loopwatt_peg_diffusion_h64`
on the Hugging Face `loopwatt` org. **⚠ All three are currently PUBLIC** — readable with no token at
all (`private=False`, verified 2026-12-08). The project's standing rule is that checkpoints stay on
the *private* org because people pass through the background of the overhead camera. These are policy
weights rather than raw video, so the exposure is far milder than a dataset leak, but it contradicts
the rule and someone should decide whether to flip them private. No datasets are in the org.

---

## 2. Seeds

**Convention:** a run takes one *base* seed and episode `i` gets `base + i`. `episode_index` also
selects the LIBERO initial state, so **every cell in one run sees the same initial states** — which
is what licenses paired exact McNemar instead of comparing two independent rates. At n=20–50 an
unpaired 95% Wilson interval is ±14 to ±20 points and almost nothing separates; paired tests are the
only reason these runs resolve anything.

| base seed | experiment | runner | n/cell |
|---|---|---|---|
| 1000 | first aligned staleness + hold sweeps | — | 10 |
| 2000 | headline (d=0 vs d=10, aligned vs naive) | `sim/run_headline.sh` | 20 |
| 3000 | second task, `libero_object[0]` | `sim/run_second_task.sh` | 50 |
| 4000 | first chunk sweep, T_a ∈ {2,5,10,20} | `sim/run_chunk_sweep.sh` | 50 |
| 5000 | matched-pair staleness split | `sim/run_staleness_split.sh` | 50 |
| **6000** | **compression screen** (sparsity + quantization) | `sim/run_compress_screen.sh` | 20 |
| **7000** | **GLUESTICK rank sweep** | `sim/run_gluestick_sweep.sh` | 20 |
| **8000** | **10-task delay-tolerance distribution** | `sim/run_task_distribution.sh` | 20 |
| 9000 | 2:4 smoke test (2 episodes, throwaway) | ad hoc | 2 |

Seeds are never reused across experiments, so any two runs above are independent draws.

**One more seed, easy to miss:** `--svd-seed`, default **0**, seeds GLUESTICK's randomized SVD. It is
*not* the rollout seed. Without it the correction bank differs on every load and two runs of the same
cell are not the same model — see §4.

---

## 3. What each run holds fixed

Every sim cell: `K=1`, `rtc=guided`, `rtc_schedule=ZEROS`, `res=512`, both cameras,
`vlm_layers=16`, `dtype=float32`, `device=mps`, LIBERO at 20 Hz (`dt=50 ms`).

| run | suite / task | T_a | d | knob swept |
|---|---|---|---|---|
| headline | `libero_spatial[0]` | 10 | 0, 10 | aligned vs naive time base |
| second task | `libero_object[0]` | 10 | 2, 4, 8, 12 | delay |
| chunk sweep | `libero_spatial[0]` | 2, 5, 10, 20 | 4 | horizon |
| staleness split | `libero_spatial[0]` | 6, 10, 20, 30, 40 | 2, 4, 6, 7, 9 | the *split* of staleness |
| compression screen | `libero_spatial[0]` | 10 | 0 | sparsity, then precision |
| GLUESTICK sweep | `libero_spatial[0]` | 10 | 0 | correction rank |
| task distribution | `libero_spatial[0..9]` | 10 | 4, 8 | task identity |

`d=0` on the compression runs is deliberate: it measures the knob's own accuracy with delay removed,
so delay never confounds the knob.

---

## 4. Compression settings — exact values

Implemented in [`sim/compress.py`](../sim/compress.py). Run `python3 sim/compress.py` to execute its
self-checks (7 assertions; all must pass).

### Sparsity — `--sparsity`

Per-layer **magnitude** pruning of all 526 `nn.Linear` weights except any whose name contains
`lm_head`. Thresholds are **per layer**, not global: a global threshold would delete whole small
layers whose weights are uniformly small, which is a different and much worse intervention.

- `--sparsity 0.1 … 0.5` — unstructured, a fraction of each layer's weights zeroed by `kthvalue`.
- `--sparsity 2:4` — structured: in every group of 4 weights along the **input** dimension, the 2
  smallest by magnitude are zeroed. This is the layout Ampere sparse tensor cores require, and it is
  what "Don't Run with Scissors" uses.

Settings swept at seed 6000: `0.1, 0.2, 0.3, 0.4, 0.5, 2:4`.

### Precision — `--wbits`

**Fake** symmetric per-output-channel integer quantization: `W ← round(W/s)·s` with one scale per row
of `W`, `s = max|W_row| / (2^(b-1) − 1)`. Weights land on an integer grid; **compute stays float**.
Per-channel rather than per-tensor because a single scale is dominated by the worst outlier channel.

Settings swept at seed 6000: `8, 6, 4` bits.

### GLUESTICK rank — `--sparsity 2:4 --rank R [--svd-seed S]`

Prune, then re-inject the top-`R` singular directions of the gap matrix `W_dense − W_pruned` as
`h(x) = W_pruned·x + A(Bᵀx)`, with `A = U_R Σ_R` and `B = V_R`. Training-free.

- `R = 0` is exactly the pruned model; full rank reconstructs dense (verified to 2.9e-06).
- The SVD is **randomized** (`torch.svd_lowrank`, oversampled by 8), so it is seeded per layer index
  inside `fork_rng` — forked because the global torch RNG also drives the policy's own flow-matching
  sampling noise, and seeding it without restoring would silently re-seed the rollout. Self-checks
  assert both reproducibility and no RNG leak.

Settings swept at seed 7000, `--svd-seed 0`: `R = 0, 8, 32, 128, 512`.

### ⚠ What these settings do and do not buy

| | accuracy effect | runtime effect **in our harness** |
|---|---|---|
| unstructured sparsity | real | **none** — a zero multiplies as fast as a non-zero |
| 2:4 sparsity | real | **none here**; needs Ampere sparse kernels (cuSPARSELt/TensorRT) we have not wired |
| `--wbits` | real | **none** — fake quant, compute stays float; real int4 matmul is unavailable on MPS |
| GLUESTICK rank | real | **real** — a genuine extra matmul, `O((d_in+d_out)·R)` vs `O(d_in·d_out)` |

**Do not quote an energy saving from the sparsity or precision cells.** Rank is the only one of the
four whose cost is measurable on the hardware we have.

---

## 5. Results so far

### Sparsity is a dial to ~0.3, then a cliff (seed 6000, n=20, d=0)

| setting | success | % of dense |
|---|---|---|
| dense | 16/20 (80%) | 100% |
| 0.1 | 12/20 (60%) | 75% |
| 0.2 | 14/20 (70%) | 88% |
| 0.3 | 9/20 (45%) | 56% |
| 0.4 | **0/20 (0%)** | 0% |
| 0.5 | **0/20 (0%)** | 0% |
| 2:4 | **0/20 (0%)** | 0% |
| 8-bit | 15/20 (75%) | 94% |
| 6-bit | 16/20 (80%) | 100% |
| 4-bit | 6/20 (30%) | 38% |

Resolved against dense by paired exact McNemar: sparsity 0.3 (p=0.0391), 0.4 / 0.5 / 2:4
(p<0.0001), 4-bit (p=0.0129). The 8-bit and 6-bit cells are unresolved (p=1.0 both).

The 2:4 collapse **reproduces the paper** (OpenVLA on LIBERO-Spatial: 85.2% dense → 0.0%) on a policy
a tenth the size. The 0.1–0.3 ramp is new: the paper reports only the single 50% 2:4 point, so the
shape of the curve between dense and collapse is not in it.

**Quantization has a cliff too, between 6 and 4 bits.** 6-bit is free (80%, identical to dense) and
4-bit costs 50 points. That sits in tension with ActTune, which runs W4A8/W4A4 and reports 97–98%
where our naive 4-bit lands at 30%. The likely explanation is that the gap *is* their method — AWQ
calibration, action-Jacobian weighting, and a decision tree choosing which layers get 4 bits, against
our uniform round-to-nearest on all 526 layers. Read it as a measure of what their calibration buys,
not as a contradiction: the comparison is confounded by model size (a 500M policy is more
quantization-sensitive than a 7B one) and by weight-only vs weight-and-activation quantization.

**The knee, as a scheduler would use it:** sparsity 0.3 is the largest level holding ≥50% of dense
success (45% = 56% of dense).

### GLUESTICK rank is dead on this policy (seed 7000, n=20, d=0)

| rank | success | L_med ms | vs dense |
|---|---|---|---|
| dense | 15/20 (75%) | 314.9 | reference |
| 0 (pruned) | 0/20 | 319.8 | 15–0, p=0.0001 |
| 8 | 0/20 | 376.7 | 15–0, p=0.0001 |
| 32 | 0/20 | 384.5 | 15–0, p=0.0001 |
| 128 | 0/20 | 418.0 | 15–0, p=0.0001 |
| 512 | 0/20 | 547.9 | 15–0, p=0.0001 |

G-1 FAIL (no intermediate point), G-2 PASS (228.1 ms span, monotone), G-3 FAIL (every `E_succ`
infinite at p=0).

**The correction is not broken — it works and still does not help.** On a frozen observation with
identical sampling noise, mean |action − dense| is 0.679 at rank 0 and 0.167 at rank 512, so rank
closes **75% of the output gap**; rank 0 vs 512 differ by 0.737, ruling out a bypassed `forward`.
The knob recovers the weights and the outputs and **none** of the task success.

**Break-even is rank 247.** 2:4 removes 254M weights; the bank is `R·(d_in+d_out)` per layer, so
above rank 247 it costs more memory than the pruning saved (rank 512 is a net **+241M** vs dense).
Every rank in the useful range ≤247 scores 0/20, so there is no rank that both recovers success and
saves memory on this policy.

**Why it worked for them.** They report rank 500 recovering ~50% on OpenVLA-7B, whose layers are
~4096 wide — about 12% of full rank. Ours is rank 512 on ~960-wide layers, **53% of full rank, five
times more relative correction, for zero recovery.** The difference is the model, not the rank: a
500M policy has no redundancy to spare once half its weights are gone. Their own flat-spectrum
mechanism predicts this.

Incidental: rank 8 already costs +57 ms for a bank of 8M params, so the correction is
**launch-overhead-bound, not FLOP-bound** — 526 extra tiny matmuls.

### B3, partly answered (seed 8000, 10 tasks, n=20)

Delay tolerance, points of success lost per tick, d=4 → d=8: min −3.8, Q1 −1.6, **median 0.6**,
Q3 2.8, max 5.0, IQR 4.4.

**G-2 PASS: task 0 (2.5 pts/tick) sits inside the IQR**, so the project's single-task results are
not built on an outlier, and B3 narrows to a caveat about success *level* rather than delay
tolerance. **G-3 fails though: 0 of 10 tasks resolve at p<0.05 and 4 of 10 have a negative slope**
(success rose with delay). At n=20 the d=4→d=8 bracket is inside the noise band for most of the
suite, so the IQR is an upper bound on the spread, not an estimate. Do not quote a ratio from it.

### Hosting and switching (measured: `analysis/hosting_switching.py`)

Switch cost, 526 layers, CPU — order of magnitude only, but the gap survives porting:

| knob | time to change | in 50 ms ticks | switchable mid-episode? |
|---|---|---|---|
| GLUESTICK rank | **0.0018 ms** | ~0 | **yes, freely** |
| K, T_a | ~0 | ~0 | yes (T_a takes effect at the next chunk) |
| precision | **463 ms** | 9 | **no** |
| sparsity | **6205 ms** | 124 | **no** |

The shortest phase we measure is ~6 ticks (300 ms), so re-deriving weights is longer than the phase
you would be reacting to. **Sparsity and precision are hosting-bound knobs**: every setting must be
resident in advance.

Rank is the exception, and for a specific reason: truncated-SVD components are **ordered by singular
value**, so the top-`R'` columns of a rank-`R` bank *are* the best rank-`R'` approximation. Verified
against direct decomposition — worst disagreement **1.33%** across R ∈ {8,32,128,512}. One bank hosts
every rank and a switch narrows a view of memory already present.

Hosting, on an 8 GB Orin NX (the board the Scissors paper names as its target):

| resident | extra | total | % of 8 GB |
|---|---|---|---|
| dense only | — | 1162 MB | 14.2% |
| + 8-bit weight bank | 489 MB | 1651 MB | 20.1% |
| + 4-bit weight bank | 244 MB | 1406 MB | 17.2% |
| + one 2:4 sparse set | 550 MB | 1711 MB | 20.9% |
| + GLUESTICK bank R=32 | **63 MB** | 1774 MB | 21.7% |
| + GLUESTICK bank R=512 | 944 MB | 2656 MB | 32.4% |

**Hosting is not the binding constraint at 500M.** It is at 7B: OpenVLA in bf16 is ~15 GB and does
not fit an 8 GB Orin *before* any bank. Model scale, not knob choice, is what breaks hosting.

---

## 6. Reproducing any of it

```bash
cd sim
# full compression screen (sparsity + precision), ~70 min
bash run_compress_screen.sh

# GLUESTICK rank sweep, ~60 min
bash run_gluestick_sweep.sh

# 10-task delay-tolerance distribution, ~2.5 h
bash run_task_distribution.sh

# one cell by hand
LIBERO_CONFIG_PATH=.libero MUJOCO_GL=cgl .venv/bin/python libero_rollout.py \
  --suite libero_spatial --task-id 0 --episodes 20 --seed 7000 \
  --k 1 --ta 10 --rtc guided --rtc-schedule ZEROS \
  --sparsity 2:4 --rank 32 --svd-seed 0 --out results/scratch.csv
```

Graders are separate from runners, so a run can be regraded without re-measuring:

```bash
python3 analysis/compress_screen.py   sim/results/compress_screen.csv
python3 analysis/gluestick_sweep.py   sim/results/gluestick_sweep.csv
python3 analysis/task_distribution.py sim/results/task_distribution.csv
python3 analysis/hosting_switching.py          # needs no GPU
python3 sim/compress.py                        # self-checks
```

Every runner writes through `check_out_header`, which **refuses to append rows whose columns do not
match the file on disk**. A schema change crashes rather than silently misaligning an old CSV. The
`compress` column is new as of 2026-12-07, so these runs cannot append to pre-12-07 files.

---

## 7. Nothing new was uploaded to Hugging Face, on purpose

Two reasons, in order of weight:

1. **There is nothing to upload that is not derivable.** Every compressed model is a deterministic
   function of one public checkpoint plus one command-line flag. Magnitude pruning and fake
   quantization are exact; the GLUESTICK bank is now seeded, so it too is bit-reproducible. Uploading
   ~1–2 GB per setting would add no information that §4 does not already carry, and would create a
   second thing to keep in sync.
2. **The cached HF token is invalid** (`whoami` → "Invalid user token", verified 2026-12-08), so an
   upload is not currently possible anyway. Two tokens were pasted into chat during this project and
   rotation has been outstanding for a while; this is consistent with them having been revoked. Run
   `hf auth login --force` when a push is actually needed.

**If Shawn wants a binary instead of a recipe**, the one worth uploading is a 2:4-pruned SmolVLA plus
its R=512 GLUESTICK bank (~2.1 GB together), because that pair serves *every* rank by slicing. Say
the word and it goes to the private org once a valid token exists.

---

## 8. Limits that apply to every number above

- **One task, almost everywhere.** Nearly all sim results are `libero_spatial[0]`. The second-task run
  showed the *shape* of the delay curve transports but the *level and knee do not* — the knee is at
  d=8 on `libero_object[0]` and d=4 on spatial. The seed-8000 run is measuring how bad this is.
- **Latency is MPS, energy is AGX.** Absolute latencies do not transfer between them; only ratios do.
  Any composed `E_succ` says so at the point of use.
- **n=20–50 per cell, one seed per experiment.** Paired tests carry the comparisons; unpaired rates at
  these n resolve almost nothing.
- **The arm energy model's quiescent constant is a datasheet guess** contributing 58% of arm energy,
  so absolute joules are not quotable. Rankings are.
- **Power cells are n=1** with a 0.024 W replicate floor. Claim magnitude, never argmin.
