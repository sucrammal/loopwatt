# P1 Lab Manual & Task Board

**Checkpoint 1 due: Mon Oct 19, 2026.** This document is both the procedure and the tracker.
Tick a box when a step is done, and link the evidence (results CSV, notebook entry, figure, W&B run) next
to it. If a step changes, edit this file in the same commit as the code that changed it.

Status legend for section headers: `TODO` · `IN PROGRESS` · `BLOCKED (why)` · `DONE`

---

## 1. Motivation and goals

LoopWatt asks whether a runtime controller that jointly picks the policy's inference budget
(DDIM steps **K**, execution horizon **T_a**) and the Jetson's power state (**S** = nvpmodel mode + GPU
clock), per task phase, beats the best static configuration and independently tuned baselines on
**energy per successful task** (compute + servo energy, all attempts).

The full study has five stages. P1 builds stage 1 and checks that the problem exists on our board:

```
Stage 1  Hardware profile: L, E_inf, P_idle, tau_sw per (K, S)    <- P1 (Oct 19)
Stage 2  Policy quality profile: denoising + staleness error/phase <- Nov 2
Stage 3  Per-phase lookup table                                     <- Nov 2
Stage 4  Live controller on the arm                                 <- Nov 2 - Nov 23
Stage 5  Head-to-head vs baselines, 20 trials each                  <- Dec 7
```

Professor's guidance for P1:

> Focus on getting a stable policy running on one task with a fixed configuration, measuring latency and
> energy over complete action chunks, and checking hardware switching overhead. Those early results
> should help us decide how to design the controller.

For the full project story (problem, knobs, controller, baselines, H1–H4) read
[`overview.md`](overview.md) first.

So P1 has three required results, each tied to a controller design decision:

| # | Required result | Controller decision it settles |
|---|---|---|
| R1 | Stable policy on peg insertion at one fixed config (20 trials) | Diffusion Policy, or fall back to ACT (then K drops out and T_a is the only algorithmic knob) |
| R2 | Latency and energy over **complete action chunks** across modes/clocks | Is adapting K worth it (does L ever approach the chunk duration)? Lower clocks (DVFS) vs race-to-idle? |
| R3 | Hardware switching overhead (tau_sw), nvpmodel vs GPU clock | Switch modes, clocks, or both; hysteresis h (chunks to wait before switching) |

### How each result moves the project forward
- **R1 → everything downstream.** Every baseline and comparison needs a policy that works, or there's no
  "successful task" to count energy for. The fixed config is close to Static-Max, so its success rate is
  the starting point for **H3**. The DP-vs-ACT decision decides whether K exists as a knob for **H1**.
  It also checks that the fixed config doesn't stall (G1a), so we lighten the workload now, not in December.
- **R2 → the hardware half of the lookup table (stage 1)** plus two early checks on **H1**:
  (a) does the stall boundary fall *inside* our knob range (G1b)? If L is far below every chunk duration,
  the knobs never interact and H1 is dead. If L is too high everywhere, nothing is feasible.
  (b) do low power states save energy over a whole chunk (G2)? If race-to-idle wins, the hardware knob
  becomes "when to idle". The hypotheses stay the same, the controller design changes. R2 also builds the
  power rig that **H2** and **H4** depend on. Saturday's trial traces give a first servo-vs-Jetson split
  (an early H4 check).
- **R3 → whether per-phase switching is possible at all (G3).** H1/H2 assume switching is cheap enough to
  do at phase boundaries. If mode changes take longer than a chunk or need a reboot, the controller
  switches GPU clocks only. tau_sw also sets the hysteresis h.

### What we want to find: the stall boundary inside the knob range
The controller targets **small positive slack**: the lowest-power configuration whose slack stays above
a safety margin sigma. Negative slack stalls the arm (servos burn power while waiting). Large positive
slack means the Jetson ran faster than needed and spent power for nothing. A slow board isn't a problem
in itself: slow configurations are simply ruled out. It only becomes a problem if *even the fastest
configuration with acceptable action quality* misses the deadline. Then we lighten the workload
(TensorRT, smaller K, horizon 32, longer T_a). A board that's too fast is equally bad: slack is large
everywhere, the answer is always "lowest power state", and there's no tradeoff to study.

Stretch (only if R1–R3 are done): offline phase detector on the demos; servo energy breakdown
(moving / holding / stalled); PyTorch vs TensorRT comparison on the arm.

### P1 exit criteria
- [ ] R1: 20-trial table at the fixed config, with the DP-or-ACT decision made
- [ ] R2: latency grid + complete-chunk power, measured on the Jetson, energy calibrated with the INA260
- [ ] R3: tau_sw for nvpmodel mode changes and for GPU clock changes
- [ ] Report written as "result → decision", figures regenerate from a tagged commit (`p1`)

---

## 2. Terms (plain-text formulas)

| Symbol | Meaning |
|---|---|
| K | DDIM denoising steps per inference: {4, 8, 16} |
| T_a | Actions executed per chunk before switching to the next chunk: {8, 16, 32} |
| dt | Control period = 1/30 s = 33.3 ms |
| chunk duration | T_a × dt (8 → 267 ms, 16 → 533 ms, 32 → 1067 ms) |
| horizon | Actions predicted per inference (fixed at training): 64 |
| S | Power state: nvpmodel mode + GPU clock |
| L | Latency of one inference (obs in → action chunk out) |
| d | Delay in control steps = ceil(L / dt). The new chunk starts at index d |
| E_inf | Energy of one inference ≈ P_busy × L |
| P_idle | Board power while waiting between inferences, in state S |
| P_chunk | Average power over a complete chunk = (E_inf + P_idle × (T_a×dt − L)) / (T_a×dt) |
| stall | L > chunk duration: the arm runs out of actions and waits (servos still draw power) |
| tau_sw | Time for a power-state change to take effect (clock at target, latency stable) |
| async constraint | T_a + d ≤ horizon − (n_obs_steps − 1) = horizon − 1 |

| slack | (time left in the current chunk) − L. Target: small but ≥ sigma (safety margin) |

### Three groups of knobs

| Group | Knobs | When set | Changes L? |
|---|---|---|---|
| Fixed by training (frozen in P1) | horizon, n_obs_steps, cameras, image resize | At training time. Changing them means retraining | Yes: longer horizon / bigger images mean more work per step |
| Runtime knobs (the experiment) | K, T_a, S | Any chunk, no retraining | K and S do. **T_a does not change L, only the deadline** (T_a × dt) |
| Engine | PyTorch / TensorRT FP16 | Per deployment | Yes, possibly several times |

Rule of thumb from the Mac smoke test: L ≈ encoder (~7 ms) + K × (one denoising step, ~33 ms on the Mac).
The denoising steps dominate. Per-step time depends on S, horizon and engine. A configuration is
feasible when L (p99) + sigma ≤ T_a × dt.

The measured P_chunk (duty runs, P1.7) is the ground truth. The formula assumes power drops to P_idle
instantly after each inference. Measuring it tells us whether that holds.

---

## 3. Frozen configuration

Change any of these only by team agreement, and record the change in §11.

| Area | Setting |
|---|---|
| Board | Jetson Orin Nano Super dev kit, JetPack 6.x, sudo access |
| Power states | nvpmodel modes 7 W, 15 W, 25 W, MAXN SUPER (IDs from `nvpmodel -p --verbose`) × 3–4 GPU clocks each |
| Arm | SO-100 follower + leader (Feetech STS3215, IDs 1–6), existing calibration `my_follower` / `my_leader` |
| Cameras | `front` (overhead webcam, TheRobotStudio overhead mount) and `wrist` (32×32 UVC module), 640×480, 30 fps, `fourcc: MJPG` |
| Task | Peg insertion, ~1 mm clearance. Fixed robot start pose. Peg starts anywhere inside a taped area split into a 2×4 grid of tiles (T1–T4 far row, T5–T8 near row, numbered left to right as seen from above with the robot at the bottom), rotated up to ±15°. Pegboard clamped |
| Demos | 56–64, one operator, one session: 8 tiles × 7–8 demos, peg position varied within each tile |
| Policy | Diffusion Policy, DDIM, horizon 64, n_obs_steps 2, n_action_steps 16, resize 240×320, crop_ratio 0.9. A horizon-32 twin is trained in parallel as a stall hedge (G1a) |
| Fallback | ACT, chunk_size 100, n_action_steps 16 |
| Engines | PyTorch (guaranteed), TensorRT FP16 (attempted; dropped for P1 if not working by Fri Oct 16) |
| Execution | Asynchronous. Next inference runs while the chunk executes. New chunk starts at index d, hard switch (crossfade only if jerks hurt) |
| Fixed config (R1) | MAXN SUPER, GPU clock max, K = 16, T_a = 16 (**provisional, see Gate G1**) |
| Eval | 20 fixed eval positions, 2–3 per tile (`robot/eval_positions.csv`, tile-relative u/v), fixed randomized order (`robot/eval_order.txt`), reused all semester. Success = peg seated and released within 45 s |
| Bar | ≥ 12/20 successes for DP, otherwise switch to ACT |

### Measurement grid (R2)
- nvpmodel mode × GPU clock (3–4 per mode)
- K ∈ {4, 8, 16}
- T_a ∈ {8, 16, 32} (complete-chunk runs only)
- horizon ∈ {32, 64}
- in-model resize ∈ {240×320, none (full 480×640)}
- engine ∈ {PyTorch, TensorRT FP16}

Run the full grid on PyTorch first, then TensorRT if ready.

---

## 4. Resources

### Hardware
| Item | Qty | Status | Notes |
|---|---|---|---|
| Jetson Orin Nano Super dev kit + 19 V supply | 1 | ☐ in hand | Confirm the barrel-jack size on the supply (expected 5.5 × 2.5 mm) |
| NVMe SSD for the Jetson | 1 | ☐ | Recommended over microSD for datasets and engine builds |
| SO-100 follower + leader + servo PSU | 1 set | ✅ | Calibrated, teleop tested |
| Overhead webcam + mount, wrist cam + mount | 1 each | ✅ | |
| Peg + pegboard fixture (~1 mm clearance) | 1 | ✅ | Chamfer if the 1 mm check fails |
| Adafruit INA260 breakout (#4226) | 2 | ☐ arriving Thu Oct 15 | #1 Jetson input, #2 servo supply |
| Arduino | 1 | ✅ | Note the logic level (5 V or 3.3 V) |
| 3.3 V ↔ 5 V level shifter | 1 | ☐ | Only if the Arduino runs at 5 V (Jetson GPIO is 3.3 V) |
| Barrel-jack pigtails (M/F) for Jetson + servo PSU | 2 pairs | ☐ | Match each plug |
| Terminal blocks / lever nuts, jumper wires, solder | — | ☐ | |
| Multimeter (or PSU with a current display) | 1 | ☐ | Sanity check for the INA260s |
| Tape, clamps, marker, phone for photos/video | — | ☐ | |

### Software
| Item | Where | Notes |
|---|---|---|
| LeRobot 0.6.2 (`[core_scripts,feetech,diffusion]`) | Mac + Jetson | Requires Python ≥ 3.12 |
| JetPack 6.x (Python 3.10), TensorRT, `trtexec` | Jetson | Bundled with JetPack |
| PyTorch with CUDA for Jetson | Jetson | Python 3.12 container/wheel, or vendor the policy code into 3.10 (P1.4) |
| `tegrastats`, `nvpmodel`, `jetson_clocks` | Jetson | Built in |
| Arduino IDE + Adafruit INA260 library | Laptop | |

### Accounts and compute
- [ ] Hugging Face org for the team (datasets + checkpoints); everyone runs `hf auth login`
- [ ] Weights & Biases team project; everyone runs `wandb login`
- [ ] Rented GPU for training (Hugging Face Jobs via `lerobot-train --job.target=...`, or any cloud GPU). `hf jobs hardware` lists flavors and prices
- [ ] GitHub repo with all three members

---

## 5. Schedule

| Day | Robot / data | Jetson | Policy |
|---|---|---|---|
| Mon 10/12 | P1.0 accounts, order parts | — | — |
| Tue 10/13 | P1.1 fixture, 1 mm check; P1.2 demos (one session) | P1.4 bring-up, **G1a quick check before training launches**; P1.5 export | P1.3 smoke run, then full training (horizon 64 **and** 32 in parallel) |
| Wed 10/14 | Eval sheet, servo logging script | P1.6 latency grid, **Gate G1**; P1.7 tegrastats runs; P1.8 tau_sw | Monitor training |
| Thu 10/15 | P1.9 wire INA260s | P1.10 runtime | Checkpoint selection |
| Fri 10/16 | P1.11 first rollouts | P1.7 + P1.8 with INA260, **Gate G2** | TensorRT engines from the real checkpoint, **Gate G4** |
| Sat 10/17 | P1.11 20 trials, **Gate G5** | (power logging) | — |
| Sun 10/18 | P1.12 analysis and report | | |
| Mon 10/19 | Tag `p1`, submit | | |

The longest chain of dependent steps is fixture → demos → training → trials. Nothing else may block it.

---

## 6. Procedures

Each procedure lists: **Purpose**, **Needs**, **Steps**, **Outputs**, **Done when**.

### P1.0 Repo, accounts, ordering — `TODO`
**Purpose:** everyone can push code, data and runs to shared places.
- [ ] Create the GitHub repo from this folder and add all members
- [ ] Hugging Face org created, all members added, `hf auth login` on every machine
- [ ] W&B project created, `wandb login` on every machine
- [ ] Order the missing parts in §4 (pigtails, level shifter, terminals)
- [ ] Check the Jetson's DC input spec (voltage, plug size)

### P1.1 Fixture and workspace — `TODO`
**Purpose:** a task that's repeatable between Tuesday's demos and Saturday's trials.
**Needs:** fixture, tape, clamps, both cameras mounted.
- [ ] Clamp/screw the pegboard down; tape its outline
- [ ] Tape the peg area's **outer edge** and put tick marks on the tape at the tile boundaries (2×4 tiles). No marks inside the area: the cameras would see them and the policy could learn them as cues. Record the tile size in the notebook
- [ ] Eval positions: use `robot/eval_positions.csv` (tile, u, v, rotation). Place with a ruler or a removable paper template; never leave marks inside the area. Mark a reference face on the peg so 0° is unambiguous
- [ ] Mark the robot start pose (photo + joint readings)
- [ ] Photograph the full layout from above (commit to `docs/setup/`)
- [ ] Overhead view: peg area and hole both visible, not blocked by the arm during insertion
- [ ] Wrist view: hole visible during the last few cm of insertion
- [ ] Wrist cable routed with slack and strain relief
- [ ] Lighting fixed (blinds closed, same lamps). Note the setup in the notebook
- [ ] **1 mm check:** 10 teleop insertions. ≥ 9 smooth → proceed. Otherwise add a 1–2 mm 45° chamfer and repeat

**Done when:** layout photos committed, 1 mm check passed and logged.

### P1.2 Demonstration collection — `TODO`
**Purpose:** training data for R1, and later the replay stream for stage 2.
**Needs:** P1.1 done, HF login. Record on the Mac by default. Record on the Jetson only if LeRobot
already runs there (same drivers as the trials, and exposure can be locked with `v4l2-ctl`).
- [ ] Find camera indices: `lerobot-find-cameras opencv`
- [ ] If recording on the Mac: save a 10 s reference clip from both cameras of the static scene (arm at the start pose, peg in the middle of T6) to compare against the Jetson later
- [ ] Record (one session, a break every 15–20 episodes):
  ```bash
  lerobot-record \
    --robot.type=so100_follower --robot.port=<follower port> --robot.id=my_follower \
    --robot.cameras="{ front: {type: opencv, index_or_path: <i>, width: 640, height: 480, fps: 30, fourcc: MJPG}, wrist: {type: opencv, index_or_path: <j>, width: 640, height: 480, fps: 30, fourcc: MJPG}}" \
    --teleop.type=so100_leader --teleop.port=<leader port> --teleop.id=my_leader \
    --dataset.repo_id=<hf_org>/loopwatt_peg --dataset.no_stamp=true \
    --dataset.single_task="Pick up the peg and insert it into the hole" \
    --dataset.num_episodes=60 --dataset.episode_time_s=45 --dataset.reset_time_s=15
  ```
  Mac ports: follower `/dev/tty.usbmodem59700728541`, leader `/dev/tty.usbmodem58FA0922751`.
  To add episodes to an existing dataset: `--resume=true --dataset.root=<local path>`, and set
  `--dataset.num_episodes` to the number of **additional** episodes.
- [ ] Every episode: fixed start pose → grasp → insert → release → return. Same strategy every time
- [ ] Keep a per-tile tally (7–8 per tile; vary the spot within the tile and the rotation every time)
- [ ] Spot-check 2–3 episodes partway through (`lerobot-dataset-viz`)
- [ ] Review all episodes after the session; delete failed or sloppy ones
- [ ] Push to the Hub; record the final episode count and repo id in the notebook

**Done when:** ≥ 50 clean episodes on the Hub.

### P1.3 Policy training — `TODO`
**Dataset:** `loopwatt/loopwatt_peg_clean` (private, 65 episodes, 33,887 frames, verified 2026-10-14). Raw recording kept untouched as `loopwatt/loopwatt_peg` (66 episodes); the clean copy drops raw episode 15 (8.8 s idle at the start).
**Purpose:** the policy for R1.
**Needs:** the dataset on the Hub, a rented GPU.
- [ ] Smoke run (~2k steps) on the first ~10 episodes, for DP and ACT: pipeline works end to end, checkpoint loads locally, action shape is (16, 6)
- [ ] Full DP run (keep 5 episodes out for validation):
  ```bash
  lerobot-train --dataset.repo_id=loopwatt/loopwatt_peg_clean --policy.type=diffusion \
    --policy.horizon=64 --policy.n_obs_steps=2 --policy.n_action_steps=16 --policy.drop_n_last_frames=47 \
    --policy.noise_scheduler_type=DDIM --policy.num_inference_steps=16 \
    --policy.resize_shape="[240,320]" --policy.crop_ratio=0.9 \
    --policy.repo_id=<hf_org>/dp_peg_v1 --save_checkpoint_to_hub=true --wandb.enable=true \
    --job.target=<gpu flavor>
  ```
  (drop_n_last_frames = horizon − n_action_steps − n_obs_steps + 1 = 47)
- [ ] Full DP run, **horizon-32 twin**, launched at the same time: same command with
  `--policy.horizon=32 --policy.drop_n_last_frames=15 --policy.repo_id=<hf_org>/dp_peg_h32_v1`.
  This is the stall hedge: if G1a shows horizon 64 is too slow, the replacement is already trained
  instead of costing a day. If the G1a quick check (P1.4) already came back clean, it doubles as the
  horizon 32-vs-64 comparison
- [ ] Before launching: read the G1a quick-check result from P1.4. If even horizon 32 at K = 16 stalls
  at MAXN SUPER, raise it with the team before spending GPU hours (options: K = 8 default, T_a = 32)
- [ ] Full ACT run in parallel: `--policy.type=act --policy.n_action_steps=16`, rest default
- [ ] Pick checkpoints by error on the held-out episodes (W&B); note the step counts

**Done when:** selected DP checkpoints (horizon 64 and 32) and an ACT checkpoint are on the Hub.

### P1.4 Jetson bring-up — `TODO`
**Purpose:** a known, controlled measurement platform.
- [ ] Record the system details in the notebook:
  ```bash
  cat /etc/nv_tegra_release; python3 --version
  sudo nvpmodel -q; sudo nvpmodel -p --verbose   # mode IDs and limits
  ls /sys/class/devfreq/                          # GPU node; read its available_frequencies
  dpkg -l | grep -i -E "tensorrt|cuda"
  ```
- [ ] Map mode names (7 W / 15 W / 25 W / MAXN SUPER) to IDs; note which mode changes ask for a reboot
- [ ] Pick 3–4 GPU clocks per mode from `available_frequencies`
- [ ] Fan at a fixed speed for all measurements (document how)
- [ ] PyTorch path (limit to half a day per option): (a) Python 3.12 env (container or uv) + Jetson PyTorch wheel + LeRobot; (b) otherwise copy LeRobot's diffusion/ACT model code into a Python 3.10 env with Jetson PyTorch
- [ ] `bench/chunk_bench.py --device cuda --tag smoke --ks 4 --ta 16 --busy-s 5 --duty-s 5 --idle-s 5` runs and shows tegrastats power
- [ ] **G1a quick check (before training launches, ~2 min):** at MAXN SUPER with GPU clocks maxed
  (`sudo jetson_clocks`):
  ```bash
  python bench/chunk_bench.py --device cuda --tag MAXNSUPER_gpumax_g1a --ks 8 16 --ta 16 --horizon 64
  python bench/chunk_bench.py --device cuda --tag MAXNSUPER_gpumax_g1a --ks 8 16 --ta 16 --horizon 32
  ```
  Post the K = 16 p99 latencies for both horizons to the team. Rule in §7 (G1a)
- [ ] Optional: LeRobot recording works on the Jetson (enables recording demos there)

**Done when:** the smoke run prints latency and power on the Jetson.

### P1.5 TensorRT export — `TODO` (attempted; not required for P1)
**Purpose:** the deployment engine, as a second axis on the latency grid.
- [ ] On a laptop, export DP (random weights, frozen shapes) to two ONNX graphs: **image encoder** (cameras + state → conditioning vector, run once per inference) and **denoising network** (noisy actions, timestep, conditioning → noise prediction, run K times)
- [ ] Build FP16 engines on the Jetson with `trtexec`, clocks pinned during the build (note the clock)
- [ ] DDIM sampling loop in Python around the denoising engine
- [ ] **Equivalence check:** same observation and same starting noise into PyTorch and TensorRT. Max action difference must be much smaller than the difference between K = 16 and K = 4 actions. Log both numbers
- [ ] Export ACT (single forward pass) the same way
- [ ] Rebuild engines from the real checkpoint once P1.3 finishes

**Done when:** the equivalence check passes and the engines run in `bench/`.

### What R2 builds: the hardware profile (P1.6–P1.8 fill it)

Three tables. Together they are stage 1 of the lookup table. In November, stage 2 adds per-phase quality
columns, and the controller's table is the per-phase minimum over the joined result.

**Table A: one inference** (P1.6). One row per power state × K × engine (× horizon, resize variants).

| S (mode, GPU MHz) | K | engine | L_med (ms) | L_p99 (ms) | P_busy (W) | E_inf = P_busy × L_med (J) | P_idle(S) (W) |
|---|---|---|---|---|---|---|---|

**Table B: one complete chunk** (P1.7). Table A × T_a. This is the table the allocator minimizes over.

| S | K | T_a | chunk (ms) = T_a × 33.3 | slack (ms) = chunk − L_p99 | feasible = slack ≥ sigma | P_chunk measured (W) | P_chunk formula (W) | E_chunk = P_chunk × chunk (J) |
|---|---|---|---|---|---|---|---|---|

Within one T_a, the chunk length is fixed, so the lowest P_chunk is also the lowest E_chunk. Across
T_a values, compare P_chunk: the arm moves at a fixed control rate, so task time doesn't depend on the
configuration, and energy over a phase = P_chunk × phase duration.

**Table C: switching** (P1.8).

| from → to | type (mode / clock) | t_return (ms) | t_clock_at_target (ms) | t_latency_stable (ms) | p95 (ms) | reboot? | in-flight inference slowdown (ms) |
|---|---|---|---|---|---|---|---|

**What we read off these tables for P1**

1. **Feasibility map:** for each (K, T_a), which power states don't stall. Where the stall boundary
   falls answers G1a and G1b.
2. **Best power state per (K, T_a):** among the feasible states, which has the lowest P_chunk. If the
   answer *changes* across the (K, T_a) grid, that's the hardware half of H1's coupling, measured before
   any controller exists. (The proposal's H1 promises exactly this map.)
3. **DVFS vs race-to-idle (G2):** for a fixed (K, T_a), plot P_chunk against power state. If it falls as
   the state gets slower, DVFS wins. If it's lowest at max clocks, race-to-idle wins.
4. **Formula vs measurement:** if the measured P_chunk is well above the formula, power doesn't drop to
   idle instantly after inference. The allocator then has to use the measured value.
5. **Switch budget (G3):** compare Table C's times to the slack in Table B. A switch is only allowed in
   a chunk where L + tau_sw + sigma ≤ chunk duration.

**Size:** 4 modes × ~3 clocks = ~12 power states. The main config (horizon 64, 240×320, PyTorch) gets
K × T_a in full (~4 min per power state, ~1 h total). The variants (horizon 32, full resolution,
TensorRT) get latency plus T_a = 16 only.

### P1.6 Latency grid (R2) — `TODO`
**Purpose:** L for every (K, S, horizon, resize, engine). It decides whether the knobs interact at all:
if L is far below every chunk duration, the deadline and staleness constraints never bind, and joint
tuning gives the same result as tuning each knob separately.
**Needs:** P1.4. Offline: no arm, no cameras. Random weights are fine (compute doesn't depend on them).
- [ ] For each mode: `sudo nvpmodel -m <id>`, then for each GPU clock pin it (write the target to the GPU devfreq node's `min_freq` and `max_freq`), confirm via `cur_freq`, then run:
  ```bash
  python bench/chunk_bench.py --device cuda --tag <mode>_gpu<MHz> --ks 4 8 16 --ta 8 16 32
  python bench/chunk_bench.py --device cuda --tag <mode>_gpu<MHz> --horizon 32 --ta 8 16
  python bench/chunk_bench.py --device cuda --tag <mode>_gpu<MHz> --resize 0 0
  ```
- [ ] Repeat with the TensorRT engine if P1.5 passed
- [ ] Log GPU temperature (the script records it); re-run any point taken while throttling
- [ ] **Gate G1** (see §7)

**Outputs:** `results/chunk_bench.csv`, latency heatmap.

### P1.7 Complete-chunk energy (R2) — `TODO`
**Purpose:** energy over the whole chunk (inference + idle tail), per (K, T_a, S). This answers the
Week-1 gate: do low-power states save energy per chunk, or does race-to-idle win?
**Needs:** P1.6 (tegrastats pass, Wed); P1.9 (INA260 pass, Fri).
- [ ] Wed, tegrastats pass: the `duty` and `idle` rows from P1.6 already contain this (VDD_IN)
- [ ] Fri, INA260 pass: re-run a representative subset (every mode × max/min clock × K {4, 16} × T_a {8, 32}) with INA260 #1 logging and GPIO markers
- [ ] From the marked traces: E_inf per inference, P_idle, and the **power drop-off time** after each inference
- [ ] Fit tegrastats VDD_IN against the INA260, per mode (offset, slope, R²)
- [ ] Compare the measured P_chunk with the formula in §2
- [ ] **Gate G2**

**Outputs:** calibrated P_chunk table, power trace figure with inference markers.

### P1.8 Switching overhead (R3) — `TODO`
**Purpose:** what a runtime power-state change costs. A switch must fit inside the chunk's spare time,
or the arm stalls. A grasp lasts only a handful of chunks.
- [ ] **Mode switches:** for each ordered pair of modes, time (a) until `nvpmodel -m` returns, (b) until the GPU clock reaches the new mode's level, (c) until inference latency is stable again. Note any switch that requires a reboot
- [ ] **Clock switches:** the same three times for direct devfreq writes (low → high and high → low)
- [ ] Switch **during** an inference: does that inference slow down or pause? By how much?
- [ ] ≥ 20 repetitions each; report median and p95
- [ ] Fri: repeat a subset with INA260 logging to see when power settles
- [ ] **Gate G3**

**Outputs:** `results/switch_overhead.csv`, bar chart.

### P1.9 Power measurement rig — `TODO` (parts arrive Thu Oct 15)
**Purpose:** calibrated compute and servo power, sampled fast enough to resolve each inference.
- [ ] Solder-bridge **A0** on one INA260 → address 0x41 (the other stays 0x40). Label them
- [ ] INA260 #1 inline on the Jetson DC input: supply + → VIN+, VIN− → Jetson +
- [ ] INA260 #2 inline on the servo supply: PSU + → VIN+, VIN− → Waveshare board +
- [ ] Both: VCC/GND/SDA/SCL to the Arduino; **all grounds common** (Jetson, Arduino, both PSUs)
- [ ] Jetson GPIO (pick a free 40-pin header pin, record it) → level shifter (if 5 V Arduino) → Arduino interrupt pin
- [ ] Firmware: I2C at 400 kHz; short conversion time and light averaging; read current/voltage/power from both sensors at 500 Hz–1 kHz; stream `t_us,marker,I1,V1,P1,I2,V2,P2` over serial at ≥ 500 kbaud
- [ ] Laptop logger script → CSV in `results/raw/` (git-ignored; upload large traces to the Hub/Drive)
- [ ] Sanity check: idle and loaded readings of each sensor vs a multimeter or the PSU display, within a few %
- [ ] Commit the firmware to `power/` and a wiring photo to `docs/setup/`

**Done when:** a 60 s trace shows Jetson and servo power with inference markers lined up.

### P1.10 Runtime (two processes, async) — `TODO`
**Purpose:** run the policy on the arm the way the paper describes.
- [ ] **Robot process** (LeRobot, Python 3.12): 30 Hz loop, cameras, motor bus, executes the current chunk
- [ ] **Inference process** (PyTorch or TensorRT, chosen by a flag): receives observations, returns chunks. Link over shared memory or ZeroMQ
- [ ] Async: request the next chunk while the current one executes; start the new chunk at index d = ceil(L/dt)
- [ ] GPIO marker high/low around each inference
- [ ] Log per chunk: timestamp, config, L, d, stall (yes/no)
- [ ] Copy calibration JSONs to the Jetson (`~/.cache/huggingface/lerobot/calibration/robots/so_follower/my_follower.json` and `.../teleoperators/so_leader/my_leader.json`). Ports become `/dev/ttyACM*`
- [ ] If demos were recorded on the Mac: compare the Jetson reference clip with the Mac one; fix exposure/white balance if they differ

**Done when:** the arm runs a policy end to end on the Jetson with per-chunk logs.

### P1.11 Rollouts and 20-trial evaluation (R1) — `TODO`
**Purpose:** a stable policy at the fixed config.
- [ ] Fri: 5 practice rollouts at spots that aren't eval positions. Debug camera order, action scaling, chunk-boundary jerks (add a short crossfade if they hurt peg mating)
- [ ] Sat: warm up at the fixed config for 10 min. Start the INA260 logger and video recording
- [ ] Use the fixed order in `robot/eval_order.txt`
- [ ] 20 DP trials. Per trial log: position, success, time to success, stalls, notes, video file
- [ ] **Gate G5**: < 12/20 → 20 ACT trials at the same positions
- [ ] If TensorRT is ready: 20 trials with it at the same config

**Outputs:** `results/p1_trials.csv`, power traces, videos.

### P1.12 Analysis and report — `TODO`
- [ ] Fig 1: latency heatmap (mode × clock), one panel per K / engine, chunk durations marked
- [ ] Fig 2: power trace over a few chunks with inference markers (Jetson + servo)
- [ ] Fig 3: P_chunk vs power state for each (K, T_a): the Week-1 gate result
- [ ] Fig 4: tau_sw, mode vs clock switches
- [ ] Table: 20-trial results (success, time, stalls, energy per episode)
- [ ] Write the report (outline in §9). Every figure comes from a script in `analysis/`
- [ ] Tag the commit `p1`

---

## 7. Decision gates

| Gate | When | Test | Rule |
|---|---|---|---|
| G1a: fixed config feasible | **Tue** (quick check, P1.4); confirmed Wed in the full grid | p99 L at MAXN SUPER, max clock, K = 16 vs the 533 ms chunk (T_a = 16) | p99 L must be ≤ ~450 ms (leaves sigma ≈ 80 ms). Otherwise pick the first that fits: horizon 32 (already training); K = 8; T_a = 32; TensorRT once G4 passes. Update §3 |
| G1b: coupling exists | Wed | L at the lowest mode, K = 16 vs chunk duration (T_a = 8: 267 ms) | If L < ~30% of the chunk duration in every mode → make the workload heavier (full 480×640) before going further |
| G2: DVFS vs race-to-idle | Fri | Measured P_chunk vs power state (INA260) | If max clocks + idling wins, the hardware knob becomes idle-state management (proposal's fallback). Metric and hypotheses unchanged |
| G3: switching granularity | Wed/Fri | tau_sw vs chunk spare time | If mode switches exceed one chunk or need a reboot → switch GPU clocks only. Set hysteresis h from tau_sw |
| G4: TensorRT in P1? | Fri night | Equivalence check + engines from the real checkpoint | Not ready → P1 is PyTorch only; TensorRT moves to Nov 2 |
| G5: policy | Sat | DP successes out of 20 | < 12 → ACT, as the proposal pre-commits |
| G6: tegrastats usable | Fri | Fit vs INA260 | Poor fit → INA260 only, drop the transfer-calibration claim |

Early warning (Oct 12): random-weight DP, horizon 64, 2 cams resized to 240×320, on the Mac GPU (MPS):
K = 4 → 139 ms, K = 16 → 535 ms. That's not the Jetson, but it shows G1a is a real risk, so the quick
check runs Tuesday, before training launches.

Why a stall matters for R1: with async execution the next chunk has to be ready before the current one
runs out (533 ms at T_a = 16). If not, the arm stops and waits at every chunk boundary. That stop-and-go
motion never appeared in the smooth demos. Even without a stall, L ≈ 533 ms means every executed action
is based on an image half a second old (d = 16). In the last millimeters of insertion, the policy is
reacting to where the peg *was*. Trials could then fail for timing reasons, and the 12/20 rule would
switch us to ACT for the wrong reason.

---

## 8. Fallbacks

| If… | Then… |
|---|---|
| 1 mm check fails | Chamfer and repeat. Don't lower the 12/20 bar |
| PyTorch/LeRobot not running on the Jetson by Thu | Run rollouts with inference on the Mac. Energy results still come from the Jetson benchmark. Say so in the report |
| TensorRT not ready by Fri | P1 is PyTorch only |
| Fixed config stalls (G1a) | Horizon 32 (already training) → K = 8 → T_a = 32 → TensorRT once G4 passes |
| L far below the chunk duration everywhere (G1b) | Report it. Heavier workload (full resolution) for the rest of the project |
| INA260 rig not working by Fri | Report tegrastats numbers marked "uncalibrated" |
| Mac-vs-Jetson image mismatch | Lock exposure/WB on the Jetson. If that fails, record ~10 Jetson demos and fine-tune briefly |
| DP < 12/20 | ACT |

---

## 9. Report outline (P1)

1. Setup and changes from the proposal (§11)
2. Results as decisions: one subsection per gate (G1–G6) with the number, the figure, the decision
3. Policy: 20-trial table, failure modes seen
4. Updated risks and the plan for Nov 2 (stage 2 quality profile + first lookup table)

---

## 10. Data and results conventions

- **Datasets and checkpoints:** Hugging Face Hub under the team org. Never in git.
- **Small results** (`results/*.csv`): committed. Large raw traces (`results/raw/`): git-ignored; upload to the Hub/Drive and link them in the notebook.
- **Every results row** carries: run_id, date, git commit (put it in the notebook entry), board, JetPack, engine, precision, mode, GPU clock, K, T_a, horizon, resize, power source, temperature.
- **Notebook:** one file per session in `docs/notebook/YYYY-MM-DD_<topic>.md`, from `TEMPLATE.md`.
- **Tags:** `<mode>_gpu<MHz>`, e.g. `15W_gpu612`, `MAXNSUPER_gpumax`.

---

## 11. Changes from the proposal (to state in the P1 report)

| Proposal | P1 | Why |
|---|---|---|
| INA219 + external DC meter | 2× INA260 + Arduino at ~1 kHz, GPIO markers | Integrated shunt, 15 A range (servo stalls exceed the INA219 breakout's ~3.2 A), factory calibrated, fast enough to resolve each inference |
| Diffusion Policy, horizon not stated | Horizon 64, n_action_steps 16, DDIM | Matches LeRobot's default for 30 Hz arms (~2.1 s); room for T_a up to 32 under async |
| Static-Max: T_a = policy's training horizon | Training n_action_steps = 16, so Static-Max T_a = 16 | Consistent with the fixed config |
| Single inference engine | PyTorch + TensorRT FP16 | TensorRT is the realistic deployment; adds an axis for H1 |

---

## 12. Open questions
- [ ] Servo PSU voltage (record it; the INA260 handles both 7.4 V and 12 V variants)
- [ ] Arduino model and logic level
- [ ] Exact GPU clock list per mode (from P1.4)
- [ ] Whether demos get recorded on the Jetson (depends on P1.4 timing)
