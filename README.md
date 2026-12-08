# LoopWatt

Phase-aware joint selection of inference budget and power state for edge robot policies.
COMS 6998 (AI-Native Computing), Fall 2026: Shawn Kathuria, Mikul Saravanan, Shiyao Lam.

A runtime controller picks, once per action chunk, the policy's DDIM steps **K**, execution horizon
**T_a**, and the Jetson's power state **S** (nvpmodel mode + GPU clock), from the current task phase
and remaining timing slack. It is evaluated on **energy per successful task** (compute + servo
energy, over all attempts) for peg insertion on an SO-100 arm driven by a Jetson AGX Orin 64 GB.

## Start here

| | |
|---|---|
| **Current state, hypotheses, and working rules** | [`CLAUDE.md`](CLAUDE.md) |
| Project in one page | [`docs/overview.md`](docs/overview.md) |
| **LIBERO: knob results, literature survey, open questions** | [`docs/libero_plan.md`](docs/libero_plan.md) |
| **Models, seeds and compression settings (start here to reproduce)** | [`docs/experiment_registry.md`](docs/experiment_registry.md) |
| LIBERO setup and knob commands that work on macOS | [`sim/README.md`](sim/README.md) |
| **Latest checkpoint review (Nov 30)** | [`docs/checkpoint_2026-11-30.md`](docs/checkpoint_2026-11-30.md) |
| Previous checkpoint review (Nov 18) | [`docs/checkpoint_2026-11-18.md`](docs/checkpoint_2026-11-18.md) |
| How P1 was measured, and what each gate returned | [`docs/P1_guide.md`](docs/P1_guide.md) |
| P1 results: on-arm trials and the async engine | [`docs/P1_results.md`](docs/P1_results.md) |
| The four training-config bugs, and the retrain commands | [`docs/retrain_brief_v2.md`](docs/retrain_brief_v2.md) |
| Proposal | [`paper/proposal/`](paper/proposal/) |

**Status (Nov 30 2026) — in simulation; the constraint has been identified and it is staleness.**

The hardware profile is done on two boards: 1238 rows in `results/chunk_bench.csv` (AGX Orin and
Orin Nano, separated by the `board` column). The cheapest feasible power state *does* change across
the (K, T_a) grid on both — H1's mechanism — but the gap between jointly and separately tuned is
only **1.0% (AGX) / 2.6% (Nano)**, so the power knobs are coupled too weakly to pay. The policy
also topped out at 4/20 on the real task with both offline metrics invariant to K, so the quality
profile could not price the knob the controller turns. Hence LIBERO, for statistical power and to
find a knob pair that couples. The hardware power grid stays real; sim replaces only the quality
half.

**What the sim has settled so far**, on `libero_spatial[0]` with `HuggingFaceVLA/smolvla_libero`,
n=10 per cell, paired on init state and sampling noise:

| question | answer |
|---|---|
| Does K trade accuracy for compute? | **No.** 9/7/6/6/7 at K=1..10 synchronously; K=1 is cheapest *and* best. More flow steps buy sampling variance (3.67x sample sd, 4.2x on the gripper channel), not accuracy. |
| Can we cut the 282 ms VLM prefix? | **Not on this checkpoint.** Resolution, camera subset and VLM depth each score **0/10 at d=0** — with the delay removed, so the loss is pure accuracy. The prefix is the SigLIP vision encoder, so 16->4 layers moves it only 12%. |
| What is the real delay budget? | **~500 ms (d=10)**, not the 100 ms first measured. The earlier cliff was an artifact of a mis-specified async baseline (see below). |
| Deadline or staleness? | **Staleness.** `d=5, T_a=4` stalls every chunk and scores 7/10; `d=14, T_a=20` never stalls and scores 0/10. The chunk deadline `L <= T_a*dt` does not bind in sim. |

**The correction that matters.** The async model must align the chunk's time base to the wall clock.
A chunk computed from `obs(s)` lands at `s+d`, so the action for step `s+d` is chunk index **d**,
not index 0. Executing index 0 replays an action intended for `d` steps ago. Our first staleness
sweep did exactly that, and reported a cliff between d=2 and d=5; with the index corrected the
curve is **flat at 6-7/10 all the way to d=10** and then collapses at d=14. Same policy, same
delays, 5x the usable budget. `sim/libero_rollout.py:RtcPolicy` implements the aligned model;
`QueuedPolicy` keeps the naive one as the baseline it is.

Next: knobs for tolerating delay past 500 ms, since that is now the binding constraint. Switching
overhead (R3) and the INA260 rig are still **not** done, so real actuator energy is unmeasured and
every hardware power number is uncalibrated `tegrastats`; actuator energy in sim is a correlated
proxy (H4), not joules on the arm.

**Progress log.**

| date | what changed |
|---|---|
| Oct 26 | P1: hardware profile, six pre-committed gates. G1b and G2 passed, G5 (policy ≥ 12/20) failed at 3/10, G3 and G6 never run. |
| Nov 13 | P2: joint vs decoupled tuning measured. Gap 1.0% (AGX) / 2.6% (Nano) against a 0.024 W replicate floor — the power knobs do not pay. |
| Nov 18 | Checkpoint audit. Three P2 numbers retracted, all in the same direction (training-split figures quoted as held-out). |
| Nov 25 | Pivot to LIBERO. SmolVLA added as a second policy. G7 run: K is degenerate (9/7/6/6/7 at K=1..10), mechanism measured (3.67× sample sd). H4 confirmed in sim. |
| **Nov 29–30** | **Five knob sweeps, 500 episodes.** Every latency knob closed (resolution, cameras, VLM depth all 0/10 at d=0). Async time base found mis-specified; aligned delay budget is 500 ms, 5× what was reported. Constraint identified as staleness, not the chunk deadline. |

See [`CLAUDE.md`](CLAUDE.md) for the current state and the working rules,
[`docs/libero_plan.md`](docs/libero_plan.md) for the knob results, the literature survey and the
open questions, and [`docs/checkpoint_2026-11-18.md`](docs/checkpoint_2026-11-18.md) for the audit
behind the pivot, including three P2 numbers that did not survive it.

## Layout

```
bench/      latency grid, complete-chunk power, switch overhead (runs on the Jetson)
export/     ONNX export + TensorRT engine builds
runtime/    policy loading, TensorRT U-Net swap, async chunked execution
robot/      recording, dataset upload, episode inspection, eval positions
jetson/     the two Python environments on the board, and the py3.10 port
sim/        LIBERO simulation: env setup, closed-loop rollouts, the algorithmic knob sweeps
            (knob_screen.py screens a knob's latency before any rollout is spent on it)
analysis/   results/ -> tables and figures; every number in a report regenerates from here
results/    small CSVs (committed); results/raw/ holds large traces (git-ignored)
docs/       method, results, retrain brief, scene and camera setup
paper/      proposal, checkpoint reports, final paper
```

## Setup

Workstation (recording, export, analysis):

```bash
pip install "lerobot[all] @ git+https://github.com/huggingface/lerobot.git@53feaef37b67"
```

Pin the commit. Every line number and default quoted in these docs is that commit, and **there is no
`lerobot` 0.6.2 on PyPI** — releases stop at 0.6.1, and the "0.6.2" a dev checkout reports is its
in-tree version. Datasets and checkpoints live under the private
[`loopwatt`](https://huggingface.co/loopwatt) org, so `hf auth login` with read access is required
before anything resolves a `repo_id`.

Jetson: the board needs **two** environments and the reasons are not obvious — see
[`jetson/README.md`](jetson/README.md).

Smoke test, any machine (latency only; power needs `tegrastats`):

```bash
python bench/chunk_bench.py --device mps --tag smoke --ks 4 --ta 16 \
  --busy-s 5 --duty-s 2 --idle-s 1 --out /tmp/smoke.csv   # --device cuda on NVIDIA GPUs
```

## Conventions

- Datasets and checkpoints on the Hugging Face Hub, never in git. They are private: people move
  through the background of the overhead camera.
- Small result CSVs are committed; large raw traces go in `results/raw/` (git-ignored).
- Power-state tags are `<mode>_gpu<MHz>`, e.g. `MODE_50W_gpu612`, `MAXN_gpumax`. Every results row
  carries board, engine, precision, mode, clock, K, T_a, horizon, crop, power source and temperature
  so rows from different sessions stay comparable in one file.
- The AGX is borrowed: no `apt upgrade`, no reflashing, no tokens left on disk, and restore mode 0
  before returning it.
