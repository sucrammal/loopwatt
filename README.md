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
| **LIBERO pivot: design and open questions** | [`docs/libero_plan.md`](docs/libero_plan.md) |
| LIBERO setup that actually works on macOS | [`sim/README.md`](sim/README.md) |
| Latest checkpoint review (Nov 18) | [`docs/checkpoint_2026-11-18.md`](docs/checkpoint_2026-11-18.md) |
| How P1 was measured, and what each gate returned | [`docs/P1_guide.md`](docs/P1_guide.md) |
| P1 results: on-arm trials and the async engine | [`docs/P1_results.md`](docs/P1_results.md) |
| The four training-config bugs, and the retrain commands | [`docs/retrain_brief_v2.md`](docs/retrain_brief_v2.md) |
| Proposal | [`paper/proposal/`](paper/proposal/) |

**Status (Nov 2026) — pivoting to simulation.** The hardware profile is done on two boards: 1238
rows in `results/chunk_bench.csv` (AGX Orin and Orin Nano, separated by the `board` column). The
cheapest feasible power state *does* change across the (K, T_a) grid on both — H1's mechanism — but
the gap between jointly and separately tuned is only **1.0% (AGX) / 2.6% (Nano)**, so the knobs are
coupled too weakly to pay. Meanwhile the policy tops out at 4/20 on the real task and both offline
metrics are invariant to K, so the quality profile cannot price the knob the controller is supposed
to turn. The experiment is moving to **LIBERO** simulation to get statistical power and to search for
a knob pair that couples; the hardware power grid stays real. Switching overhead (R3) and the
INA260 rig are still **not** done, so actuator energy is unmeasured and every power number here is
uncalibrated `tegrastats`.

See [`CLAUDE.md`](CLAUDE.md) for the current state and the working rules, and
[`docs/checkpoint_2026-11-18.md`](docs/checkpoint_2026-11-18.md) for the audit behind the pivot,
including three P2 numbers that did not survive it.

## Layout

```
bench/      latency grid, complete-chunk power, switch overhead (runs on the Jetson)
export/     ONNX export + TensorRT engine builds
runtime/    policy loading, TensorRT U-Net swap, async chunked execution
robot/      recording, dataset upload, episode inspection, eval positions
jetson/     the two Python environments on the board, and the py3.10 port
sim/        LIBERO simulation: env setup, closed-loop rollouts with K and T_a as knobs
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
