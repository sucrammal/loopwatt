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
