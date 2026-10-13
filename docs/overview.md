# LoopWatt in one page

## Setup
An SO-100 arm runs a learned policy (Diffusion Policy) on a Jetson Orin Nano Super, doing peg insertion.
The loop repeats: compute a chunk of actions, execute them, compute the next chunk.

## Problem
Edge-AI energy work usually counts joules per inference. For a robot that's the wrong unit: a cheap
inference that makes the arm drop the peg costs a whole retry, and the servos draw power for every
second the task takes, including stalls. The right unit is **energy per successful task**: Jetson +
servos, over all attempts including failures, divided by the number of successes.

## Three knobs
- **K:** denoising steps (4, 8, 16). Accuracy vs compute.
- **T_a:** actions executed per chunk (8, 16, 32). Fresh actions vs fewer inferences.
- **S:** the Jetson's power mode + GPU clock. Speed vs power.

They're linked. S sets latency. Latency must fit inside the chunk (T_a × 33 ms) or the arm stalls, and
latency also sets how old the executed actions are.

**Slack** = time left in the current chunk − inference latency. Negative slack: the arm stalls, and the
servos burn power while waiting. Large positive slack: the Jetson ran faster than needed and spent power
for nothing. The target is the lowest-power configuration whose slack stays just above a safety margin.

## Key observation
Tasks have phases with very different precision needs. Approach and transport are routine: cheap
settings (low K, long T_a, slow power state) are fine. Grasp and peg mating are precise: they need
accurate, fresh actions, so high K, short T_a, a fast power state, or some mix. The cheapest
combination differs by phase, and you only find it by choosing the three knobs together.

## What we build: LoopWatt
Once per chunk, a controller reads the **phase** (rule-based detector: gripper state, hand speed and
height) and the **slack**. It looks up the cheapest (K, T_a, S) for that phase that won't stall and keeps
action quality within that phase's error budget. The table is built offline from:
- a **hardware profile**: latency, energy, switch cost per configuration, measured on the Jetson without the arm (P1)
- a **policy quality profile**: how much lower K and staleness hurt actions in each phase, from replayed demos (Nov 2)

## Comparison
LoopWatt against: (0) best fixed configuration, (1) everything at maximum, (2) hardware-only adaptation,
(3) algorithm-only adaptation, (4) both tuned separately. 20 trials each, same eval positions, energy
per successful task.

## Hypotheses
- **H1 (coupling):** the best (K, T_a, S) differs by phase, and tuning hardware and algorithm separately
  misses savings. Measured as the per-phase gap between separately tuned and jointly tuned, labeled by
  which constraint binds (deadline, staleness, or neither).
- **H2 (savings):** LoopWatt uses less energy per successful task than the best fixed config and separate
  tuning. Falsified if the 95% bootstrap interval on the difference includes zero.
- **H3 (no cost to success):** success rate within a small margin of everything-at-maximum.
- **H4 (servo energy matters):** a meaningful share of savings comes from fewer or shorter attempts, so
  counting only Jetson energy ranks configurations wrongly.

## Timeline
| Date | Milestone |
|---|---|
| Oct 19 (P1) | Stable policy at one fixed config; hardware profile; switching overhead ([P1 guide](P1_guide.md)) |
| Nov 2 | Quality profile, first lookup table, controller end to end |
| Nov 6 | Midterm presentation |
| Nov 23 | Freeze task, table, baselines, trial counts, success margin |
| Dec 7 | Head-to-head results, ablations |
| Dec 11 | Poster session |
| Dec 18 | Final paper and artifact |

## P1 in one line
Make sure we have a working policy, find out where the stall boundary falls on our board, and settle
three controller design decisions: DVFS vs race-to-idle, mode vs clock switching, Diffusion Policy vs ACT.
