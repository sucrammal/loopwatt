# LoopWatt

Energy per successful task for chunked robot policies on an edge SoC.
COMS 6998 (AI-Native Computing), Fall 2026, Columbia University:
Marcus Lam, Mikul Saravanan, Shawn Kathuria.

**Paper:** [`loopwatt_paper.pdf`](https://sucrammal.github.io/loopwatt/assets/loopwatt_paper.pdf) ·
**Project page:** <https://sucrammal.github.io/loopwatt/>

We measure latency and rail power for SmolVLA on a Jetson AGX Orin (24 configurations: 12 power
states x native or TensorRT action expert) and an Orin Nano, turn each latency into action
staleness `d = ceil(L / 50 ms)` in a LIBERO simulation, model arm energy from simulated joint
torques, and price every setting by **energy per successful task** (`E_succ`, chip + arm, over all
attempts) on paired initial states.

## Results in one table

| finding | number | regenerate with |
|---|---|---|
| Joint vs decoupled tuning (the original hypothesis, H1) | 0.0% on paired episodes (p = 0.69); refuted | `analysis/slack_value.py` |
| Best fixed power state vs stock MAXN | 365 -> 355 J (-2.7%) | `analysis/acttune_budget.py` |
| Most any faster kernel could save | 30.2% of SoC energy, 8.8% of `E_succ` | `analysis/operating_point.py` |
| 20 vs 10 actions per chunk, d = 4 | success 63% -> 79%, `E_succ` 484 -> 300 J (-38%), p = 0.007 | `analysis/ta_harden.py` |
| Success vs staleness | flat to d = 4 (200 ms), then falls; d = 4 -> 8 is -22 points | `analysis/make_figures.py` (Fig. 6) |
| +10% latency budget (ActTune's rule), worst state | crosses a step, +40% `E_succ` | `analysis/acttune_budget.py` |
| Power-state switch cost on the AGX | 441 ms to settle vs 25 ms free per step | `analysis/make_figures.py` (Fig. 12) |

Success rates come from simulation; arm energy is modelled (unfitted Panda constants), not
measured. The paper's Limitations section lists what this does and does not show.

## Reproduce

Every number and figure in the paper regenerates from the committed CSVs in `results/` and
`sim/results/`; the graders need only pandas, numpy and matplotlib.

```bash
python3 analysis/operating_point.py   # smoke test: L = 96.2 ms, d = 2, p = 76%, E_succ = 355 J
python3 analysis/acttune_budget.py    # baselines table and the +10% budget analysis
python3 analysis/ta_harden.py         # the chunk-length result
python3 analysis/ta_uncertainty.py    # its interval, the T_a=20 contrast, phase durations
python3 analysis/make_figures.py      # every plot in the paper
```

To re-run simulation cells, set up `sim/` from the pinned lock file (macOS/arm64, the
environment every `sim/results/*.csv` was produced in):

```bash
cd sim && uv venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.lock
```

The paper's Artifact Appendix gives the exact commands and seeds for the chunk-length experiment.
[`docs/experiment_registry.md`](docs/experiment_registry.md) records models, seeds and settings for
every run; [`sim/README.md`](sim/README.md) covers LIBERO setup on macOS and
[`jetson/README.md`](jetson/README.md) the two Python environments on the board.

## History

The project began as a runtime controller choosing denoising steps, chunk length and power state
per chunk for peg insertion on a real SO-100 arm. The policy reached 4/20 on the arm, so success
moved to LIBERO for statistical power while the hardware power grid stayed real. The earlier
status notes, checkpoint audits and retractions are kept in `docs/` (`P1_results.md`,
`checkpoint_*.md`, `libero_plan.md`); numbers in those files predate the final analysis, so cite
the paper rather than them.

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
