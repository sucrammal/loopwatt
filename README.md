# LoopWatt

Phase-aware joint selection of inference budget and power state for edge robot policies.
COMS 6998 (AI-Native Computing), Fall 2026: Shawn Kathuria, Mikul Saravanan, Shiyao Lam.

A runtime controller picks, once per action chunk, the policy's DDIM steps **K**, execution horizon
**T_a**, and the Jetson's power state **S** (nvpmodel mode + GPU clock), from the current task phase
and remaining timing slack. It's evaluated on **energy per successful task** (compute + servo energy,
all attempts) for peg insertion on an SO-100 arm driven by a Jetson Orin Nano Super.

- Proposal: [`paper/proposal/`](paper/proposal/) (LaTeX source + compiled PDF)
- Project in one page: [`docs/overview.md`](docs/overview.md)
- **Checkpoint 1 (Oct 19) lab manual & task board: [`docs/P1_guide.md`](docs/P1_guide.md)**

## Layout

```
bench/      latency grid, complete-chunk power, switch overhead (runs on the Jetson)
export/     ONNX export + TensorRT engine builds
runtime/    robot process + inference process (PyTorch / TensorRT), async chunk execution
power/      Arduino INA260 firmware + serial logger
robot/      recording/eval helpers, eval positions, servo logging
analysis/   notebooks and scripts → figures (every figure is regenerated from here)
results/    small CSVs (committed); results/raw/ holds large traces (git-ignored)
paper/      proposal, checkpoint reports, final paper
docs/       guides, setup photos, lab notebook (docs/notebook/)
```

## Setup

Mac / Linux workstation (recording, export, analysis):
```bash
git clone https://github.com/huggingface/lerobot.git && cd lerobot   # we use lerobot 0.6.2
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[core_scripts,feetech,diffusion]"
```
Jetson: see P1.4 in the guide.

Smoke test (any machine, latency only, no power without tegrastats):
```bash
python bench/chunk_bench.py --device mps --tag smoke --ks 4 --ta 16 --busy-s 5 --duty-s 2 --idle-s 1 \
  --out /tmp/smoke.csv   # --device cuda on the Jetson / NVIDIA GPUs
```

## Working together

**Async**
- The P1 guide is the task board: tick boxes and link evidence in the same PR as the work
- One GitHub issue per gate or hypothesis (G1–G6, H1–H4), where the discussion and results live
- Short-lived branches + PRs into `main`; any teammate reviews
- One lab-notebook entry per session in `docs/notebook/` (copy `TEMPLATE.md`)
- Datasets and checkpoints on the team Hugging Face org; training runs in the team W&B project

**Sync**
- 15-minute check-ins Wed and Fri
- Shared lab blocks for hardware: wiring (Thu), trials (Sat)

**Conventions**
- Power-state tag: `<mode>_gpu<MHz>`, e.g. `15W_gpu612`, `MAXNSUPER_gpumax`
- Every results row carries board, engine, mode, clock, K, T_a, horizon, resize, power source, temperature
- Frozen P1 config lives in §3 of the P1 guide. Change it only by agreement, and log the change there
