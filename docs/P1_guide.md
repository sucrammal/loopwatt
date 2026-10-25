# P1: method, definitions, and what the gates returned

Checkpoint 1 of LoopWatt (COMS 6998, Fall 2026). This is the reference for *how* P1 was measured and
*what it decided*. For the project framing read [`overview.md`](overview.md) first; for the P1
numbers and their interpretation read [`P1_results.md`](P1_results.md).

P1 asked three questions, each tied to a controller design decision:

| # | Question | Decision it settles | Outcome |
|---|---|---|---|
| R1 | Is there a policy that succeeds often enough at one fixed config to measure energy per success? | DP or ACT; whether K is a knob at all | **No** — best block 3/10. See [`retrain_brief_v2.md`](retrain_brief_v2.md) |
| R2 | Latency and energy over **complete action chunks** across power states | Is adapting K worth it? DVFS or race-to-idle? | **Done** — 331 grid points, `results/chunk_bench.csv` |
| R3 | Power-state switching overhead (tau_sw) | Switch modes, clocks, or neither; hysteresis | **Not measured** — harness exists, never run |

R2 is the result P1 actually delivered, and it is the one the controller is built on.

## 1. Platform

Measurements are on a **Jetson AGX Orin 64 GB** (JetPack 6.0 / L4T R36.3, CUDA 12.2), not the Orin
Nano Super named in the proposal — see §6. Every row in `results/chunk_bench.csv` carries
`power_source=tegrastats:AGX_MODULE`.

| Item | Setting |
|---|---|
| Power states | nvpmodel ids 0 `MAXN` (GPU cap 1300.5 MHz), 1 `MODE_15W` (408), 2 `MODE_30W` (612), 3 `MODE_50W` (816). GPU pinned via devfreq by `bench/set_power_state.sh`; the grid covers MAXN at 306–1300 MHz and 50W at 408 / 612 / 816 |
| Arm | SO-100 follower + leader (Feetech STS3215, ids 1–6), calibrations `my_follower` / `my_leader` |
| Cameras | `front` (overhead) and `wrist`, MJPG 640×480 @ 30 fps, addressed by `/dev/v4l/by-id/` path. Exposure and white balance locked by `robot/camsettings.sh` — see [`setup/camera_settings.txt`](setup/camera_settings.txt) |
| Policy (deployed) | Diffusion Policy, DDIM, horizon 32, `n_obs_steps` 2, `n_action_steps` 16, no resize, crop [432, 576] |
| Engines | PyTorch, and a TensorRT FP16 **U-Net hybrid** (`runtime/trt_unet.py`) |
| Execution | Asynchronous chunked (`runtime/async_engine.py`, `--inference.type=asyncchunk`) |
| Python | Two envs on the board, both required — see [`../jetson/README.md`](../jetson/README.md) |

The board is borrowed: no `apt upgrade`, no reflashing, and no tokens left on disk. Restore MAXN
(mode 0) before returning it.

## 2. Terms

| Symbol | Meaning |
|---|---|
| K | DDIM denoising steps per inference: {4, 8, 16, 32} |
| T_a | Actions executed per chunk before the next chunk takes over: {8, 16, 32} |
| dt | Control period = 1/30 s = 33.3 ms |
| chunk duration | T_a × dt (8 → 267 ms, 16 → 533 ms, 32 → 1067 ms) |
| horizon | Actions predicted per inference, fixed at training time (32 for the deployed checkpoint) |
| S | Power state: nvpmodel mode + GPU clock |
| L | Latency of one inference (observation in → action chunk out) |
| d | Delay in control steps = `ceil(L / dt)`. A landing chunk's first `d` actions are already in the past |
| E_inf | Energy of one inference ≈ P_busy × L |
| P_idle | Board power while waiting between inferences, in state S |
| P_chunk | Average power over a complete chunk = (E_inf + P_idle × (T_a×dt − L)) / (T_a×dt) |
| stall | The arm runs out of actions and holds its last command while an inference finishes |
| slack | (time left in the current chunk) − L. Target: small but ≥ sigma. **sigma = 80 ms** throughout |
| tau_sw | Time for a power-state change to take effect (clock at target, latency stable) |
| staleness constraint | T_a + d ≤ horizon − (n_obs_steps − 1), i.e. ≤ 31 at horizon 32 |

### Three groups of knobs

| Group | Knobs | When set | Changes L? |
|---|---|---|---|
| Fixed by training | horizon, n_obs_steps, cameras, crop | Training time; changing them means retraining | Yes |
| Runtime (the experiment) | K, T_a, S | Any chunk, no retraining | K and S do. **T_a does not change L, only the deadline** |
| Engine | PyTorch / TensorRT FP16 hybrid | Per deployment | Yes, by ~5× per denoising step |

Measured shape of the cost on this board, at crop 432×576: PyTorch `L ≈ 21 + 41·K` ms; the TensorRT
U-Net hybrid is about `21 + 8·K` ms. The per-step figure for the hybrid is **~8 ms, not the ~4.5 ms**
extrapolated from the full-TensorRT horizon-64 grid — see `P1_results.md` for why.

## 3. The three tables R2 produces

Together they are stage 1 of the controller's lookup table. Stage 2 (the per-phase quality profile)
adds the error columns; `analysis/k_sweep.py` is the start of it.

**Table A — one inference.** One row per (S, K, engine). `L_med`, `L_p99`, `P_busy`, `E_inf`, `P_idle`.

**Table B — one complete chunk.** Table A × T_a: `slack = chunk − L_p99`, `feasible = slack ≥ sigma`,
`P_chunk` measured against the §2 formula, `E_chunk`. This is the table the allocator minimizes over.
Within one T_a the chunk length is fixed, so lowest `P_chunk` is also lowest `E_chunk`; across T_a
compare `P_chunk`, because the arm moves at a fixed control rate and task time does not depend on the
configuration.

**Table C — switching.** Per ordered pair of states: time until the write returns, until `cur_freq`
reaches target, until L is stable again, plus what a mid-inference switch costs. **Not measured.**

Both A and B regenerate from the committed CSV:

```bash
python analysis/grid_report.py results/chunk_bench.csv --resize none_crop432x576
```

Pass `--resize` whenever more than one preprocessing config is present. The H1 map is only
meaningful within a single one, and the committed CSV holds both `240x320` (early runs) and
`none_crop432x576` (the deployed shape).

## 4. What the gates returned

The proposal pre-committed six gates. Recording what each one actually returned, including the two
that were never run, is most of P1's value.

| Gate | Test | Outcome |
|---|---|---|
| **G1a** fixed config feasible | L_p99 at the top state vs the chunk, K = 16 | **Failed in PyTorch, passed via TensorRT.** PyTorch K=16 is 671 ms against a 533 ms chunk, and the staleness constraint needs T_a ≤ 10 while the deadline needs T_a ≥ 21 — infeasible at every T_a. The hybrid brings K=16 to ~128 ms (d = 4) |
| **G1b** coupling exists | Does the cheapest feasible state change across (K, T_a)? | **Passed, and this is P1's main positive result.** 4 distinct states win across the PyTorch grid, 3 across the TensorRT grid. The hardware half of H1 holds on this board, measured before any controller exists |
| **G2** DVFS vs race-to-idle | P_chunk vs power state at fixed (K, T_a) | **DVFS wins.** `50W @ 408 MHz` is cheapest in 8 of the 12 TensorRT cells (e.g. 8.0 W at K=4, T_a=32 against 24.3 W at MAXN max clock). Racing to idle loses because P_idle barely moves with the state (7.7–9.8 W) while P_busy more than doubles |
| **G3** switching granularity | tau_sw vs chunk spare time | **Not measured.** `bench/switch_bench.py` is written and takes `--reps`; it was never run, so there is no `results/switch_overhead.csv` and no hysteresis value. This is the first thing to run on the next board session |
| **G4** TensorRT usable | Equivalence vs PyTorch | **Passed as a hybrid.** The rule is that the TensorRT-vs-PyTorch action difference must be ≤ 10% of the K=16 vs K=4 difference in PyTorch — same weights, same observation, same starting noise. Checked by `export/check_equivalence.py`, and by running `runtime/trt_unet.py` directly for the U-Net-only swap |
| **G5** policy ≥ 12/20 | DP successes | **Failed.** 0/10, 1/10, 3/10 across three blocks; every block fails at the same phase. Traced to four training-config bugs, not to runtime timing |
| **G6** tegrastats calibrated | Fit vs INA260 | **Not evaluated.** The INA260 rig was never built, so every power number here is **uncalibrated** `tegrastats` module-rail power, and the servo-energy half of the metric (H4) is unmeasured |

Two honest limits follow from G3 and G6. Without tau_sw there is no evidence that per-phase switching
is cheap enough to do, which H1 and H2 assume. Without the INA260 there is no servo energy, so
"energy per successful task" is currently Jetson-only — and H4 is precisely the claim that Jetson-only
ranks configurations wrongly.

## 5. Reproducing the measurements

Order matters only in that the grid needs the engines.

The deployed shape is `--resize 0 0 --crop-shape 432 576`; pass it to every script that builds a
policy, or the numbers are not comparable with the committed CSV.

```bash
# 1. Build the TensorRT engines (on the board, lw310 env)
python export/export_onnx.py --horizon 32 --resize 0 0 --crop-shape 432 576 \
  --policy-path $HOME/ckpt/loopwatt_peg_diffusion_k8 --out export/engines/dp_peg_h32
bash export/build_engines.sh export/engines/dp_peg_h32
python export/check_equivalence.py export/engines/dp_peg_h32 --precision fp16

# 2. Latency + complete-chunk power, one invocation per power state.
#    set_power_state.sh takes positional args and prints the matching --tag on stdout.
TAG=$(sudo bash bench/set_power_state.sh 0 1300)       # mode id, GPU MHz | max | min
python bench/chunk_bench.py --device cuda --tag "$TAG" --ks 4 8 16 --ta 8 16 32 \
  --horizon 32 --resize 0 0 --crop-shape 432 576 --out results/chunk_bench.csv
#    ... repeat per state; add --engine tensorrt --engine-dir export/engines/dp_peg_h32
sudo bash bench/set_power_state.sh restore             # unpin GPU and fan, back to mode 0

# 3. Switching overhead (R3, still outstanding)
sudo -v && python bench/switch_bench.py --reps 20 --modes 0 3 \
  --horizon 32 --resize 0 0 --out results/switch_overhead.csv

# 4. Read the tables off the CSV
python analysis/grid_report.py results/chunk_bench.csv --resize none_crop432x576
```

`chunk_bench.py` and `switch_bench.py` run on **random weights** — latency and power depend on the
architecture and input shapes, not the trained values — so the grid does not wait on training.
Neither sets the power state itself; set it first and describe it in `--tag`.

`set_power_state.sh` deliberately does not use `jetson_clocks`: that pins the CPU and EMC too, and it
raised idle power from 7.0 W to 9.8 W, which would hide exactly the idle differences between modes
that dominate `E_chunk` at long T_a.

For a trial session on the arm: `bash robot/camsettings.sh`, then
`python runtime/smoke_policy.py <ckpt>`, then `runtime/rollout_async.py`. Checkpoints published with
`noise_scheduler_type: DDPM` must go through `runtime/patch_checkpoint.py` first, or LeRobot runs all
100 training timesteps (~4.1 s per inference).

## 6. Conventions

- **Datasets and checkpoints** live on the Hugging Face Hub under the `loopwatt` org, never in git.
  The datasets are **private**: people move through the background of the overhead camera.
- **Small result CSVs** are committed. Large raw traces belong in `results/raw/` (git-ignored).
- **Every results row** carries board, engine, precision, mode, GPU clock, K, T_a, horizon, crop,
  power source and temperature, so rows from different sessions stay comparable in one file.
- **Power-state tags** are `<mode>_gpu<MHz>`, e.g. `MODE_50W_gpu612`, `MAXN_gpumax`.

## 7. Changes from the proposal

| Proposal | What we did | Why |
|---|---|---|
| Jetson Orin Nano Super | **AGX Orin 64 GB** | The Nano was not available; the AGX was borrowed for the semester. It is faster, so the stall boundary sits at a higher K than the proposal assumed — G1b confirms the knobs still interact in range |
| INA219 + external DC meter | `tegrastats` module rail, uncalibrated | The 2× INA260 rig was never built. Open item, and the reason G6 and H4 are unevaluated |
| Diffusion Policy, horizon unstated | Horizon 32, `n_action_steps` 16, DDIM | Horizon 64 is infeasible in PyTorch at K=16; 32 keeps the staleness constraint satisfiable |
| Single inference engine | PyTorch + TensorRT FP16 U-Net hybrid | Only the U-Net scales with K, and swapping just it keeps LeRobot's own `select_action`, processors and scheduler intact |
| Async execution from the stack | **Our own engine** (`runtime/async_engine.py`) | LeRobot's async engine is gated behind `policy.supports_rtc()`, which only the flow-matching VLAs implement. Diffusion and ACT both inherit `return False` |
| Peg-into-hole task | Scene v2, peg into a slot | v1 was visually blind at the moment of mating. See [`setup/scene_v2_peg_into_slot.md`](setup/scene_v2_peg_into_slot.md) |
