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
| Project in one page | [`docs/overview.md`](docs/overview.md) |
| How P1 was measured, and what each gate returned | [`docs/P1_guide.md`](docs/P1_guide.md) |
| P1 results: on-arm trials and the async engine | [`docs/P1_results.md`](docs/P1_results.md) |
| The four training-config bugs, and the retrain commands | [`docs/retrain_brief_v2.md`](docs/retrain_brief_v2.md) |
| Proposal | [`paper/proposal/`](paper/proposal/) |

**Status (Oct 2026).** The hardware profile (R2) is done: 331 grid points in
`results/chunk_bench.csv`, and the cheapest feasible power state *changes* across the (K, T_a) grid,
which is the hardware half of hypothesis H1 measured before any controller exists. Switching
overhead (R3) and the calibrated INA260 power rig are **not** done, so servo energy is unmeasured and
every power number here is uncalibrated `tegrastats`. No policy yet clears the 12/20 success bar —
the cause is training-side and diagnosed in the retrain brief.

## Layout

```
bench/      latency grid, complete-chunk power, switch overhead (runs on the Jetson)
export/     ONNX export + TensorRT engine builds
runtime/    policy loading, TensorRT U-Net swap, async chunked execution
robot/      recording, dataset upload, episode inspection, eval positions
jetson/     the two Python environments on the board, and the py3.10 port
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
