# RoboTwin: is K a real knob, or degenerate?

**The question (Wan, Dec 3).** Every K result in this project came from SmolVLA, a
*flow-matching* policy, on LIBERO. Flow matching is designed to work at few steps, so
"K is degenerate" might be a property of that choice rather than of chunked control. A
*diffusion* policy trained with DDPM at 100 steps on a different benchmark is the control.

**The answer: K is a FLOOR, not a dial — and that now holds across two policy families,
two samplers and two benchmarks.**

| | policy | sampler | benchmark | floor | above the floor |
|---|---|---|---|---|---|
| this project | SmolVLA | flow matching | LIBERO | **K=1** | K=10 is *worse* (see note) |
| `runpod/` | Diffusion Policy | DDPM→DDIM | RoboTwin | **K=3** | flat within noise to K=100 |

The floor's *location* is sampler-specific — flow matching reaches it at one step, DDPM/DDIM
at three. **Its existence is not.** In neither case does spending more integration steps buy
success, so there is no accuracy/latency tradeoff for the energy model to exploit. That is
the cross-architecture evidence the LIBERO-only result could not supply.

**Note on the SmolVLA side, which got weaker on 2026-12-09.** The "K=10 is worse by 20–34
points" result is an *interaction with RTC guidance*, not a property of the policy: with
`--rtc off` the gap is −8.0 points and does not resolve (15–11, p=0.5572) against −34.0
guided (19–2, p=0.0002). See `CLAUDE.md`. So the honest cross-benchmark claim is the shared
one — **above its floor, K buys nothing** — and not the stronger "more steps hurt".

## Results (`runpod/`, Shawn)

Diffusion Policy, head camera + joint state, 600 epochs on RoboTwin's 50 `demo_clean`
episodes per task, `aloha_agilex`. 52 evaluation episodes per cell (4 shards × 13, seeds
0–3, **same scenes for every K**). SE ≈ ±5–7 points.

| K | Handover Mic | Beat Block Hammer |
|---|---|---|
| 1 | 0/52 (0%) | 1/52 (2%) |
| 2 | 0/52 (0%) | 0/52 (0%) |
| 3 | 22/52 (42%)* | not run |
| 4 | 16/52 (31%), 21/52 (40%)* | 6/52 (12%) |
| 10 | 20/52 (38%)* | 10/52 (19%) |
| 100 (native DDPM) | 20/52 (38%) | 9/52 (17%) |

\* first Handover Mic sweep (Dec 5), "leading" DDIM spacing — see below.

**Running K=3 or 4 instead of 100 costs nothing in success**, on both tasks.

### The spacing bug, and why it matters methodologically

DP pins diffusers 0.11.1, which spaces DDIM steps "leading": K=1 runs a single step at
t=0 and K=2 starts at t=50, so **the sampler never starts from the noise level the model
expects.** `DP_TRAILING=1` starts every K at t=99. K=1 and K=2 still fail with the fix, so
**the floor is real and not an artifact of the spacing.**

This is the same failure shape as the phase-conditioned delay retraction in `CLAUDE.md`:
*a treatment that did not actually apply*. It is worth stating in any write-up, because a
K=1 result measured under leading spacing would have been a measurement of the bug.

## Where things ran

- **`runpod/` — Shawn, RunPod A40 / RTX A5000.** Where the sweep actually happened.
  `runpod/scripts/bbh_k10_native.sh` is the complete working end-to-end script. Raw status
  logs in `runpod/results/`; per-episode logs on HF (`loopwatt/robotwin-dp-handover-mic`,
  `loopwatt/robotwin-dp-beat-block-hammer`).
- **`anvil/` — Mikul, Purdue Anvil (ACCESS CIS261811).** The earlier platform attempt:
  setup, a Vulkan render gate, train and sweep jobs. **No results are committed from it**,
  and it was superseded by the RunPod run. Kept because the scripts encode the real
  constraints (RoboTwin needs Linux + NVIDIA + Vulkan; the render gate is the right thing
  to check first) and because a future HPC attempt should start from them rather than
  rediscover them.

Both reach the same knob (`LW_K` on Anvil, `DP_K` on RunPod) by swapping the trained DDPM
scheduler for DDIM at load time — no retraining.

## Not done

- K=3 on Beat Block Hammer (the one gap in the table above).
- Per-phase K — low K for the reach, K≥3 at the handoff. This is the RoboTwin version of
  the phase-conditioned idea that **failed on LIBERO** (duty cycle 0.0%); the exposure gate
  from `CLAUDE.md` should be applied before trusting any result here.
- **Latency and power per K on the Jetson boards.** Without this the RoboTwin K data cannot
  enter `E_succ` — it is currently a success-vs-K curve with no energy axis, so it supports
  "K is degenerate" but contributes no joules.
- The cross cell: DP on LIBERO, or SmolVLA on RoboTwin.
