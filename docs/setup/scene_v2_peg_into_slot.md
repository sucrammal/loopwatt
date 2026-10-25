# Scene v2 — grasp the peg, insert into a slot

Replaces v1 (lift a through-hole block over a fixed peg), which was visually blind at the moment of
mating: the carried block hid the peg from the overhead camera while the wrist camera saw nothing
but the block it was holding. 40 real trials across DP and ACT produced 4 successes, none of them
at the insertion phase.

> **As built, this is a design doc and the session deviated from it.** What
> `loopwatt/loopwatt_slot_v2_full` actually contains is **76 episodes** (not the 100–150 below) of a
> **yellow block carried to a slot in a red plate** — the inverse of the red-peg-on-yellow-plate
> colour scheme specified here, using fixtures already on hand rather than the printed peg. The task
> string is `Pick up the yellow block and insert it into the slot`. The geometry below is therefore
> the intended design, not a description of the recorded data; the hue separation and the
> non-blind final alignment, which were the point, both hold either way.

In v2 the carried object is slim, so it occludes almost nothing and the target stays visible to the
overhead camera up to contact. The wrist camera becomes useful for the first time: it can hold the
peg tip and the slot mouth in the same frame during final approach.

**Unchanged, deliberately:** two cameras in their current positions, MJPG 640x480 @30, crop
[432, 576], and therefore every policy tensor shape. The TensorRT engine and the whole power grid
are built from shapes, not from the task, so none of that work is invalidated. Only the
success-rate track (R1 / gate G5) restarts.

## Kinematics this preserves

grasp (vertical) -> lift -> translate -> lower. No wrist reorientation, so it stays inside the
SO-100's 5 DOF the same way v1 did. **The peg must start upright in a stand** — if it lies flat and
has to be rotated to vertical, the task gets materially harder and the arm is poorly suited to it.

Round tip into a slot needs no rotation about z. Do not use a square peg; it adds a rotational
constraint for nothing.

## Peg (print matte red)

Total height 75 mm, printed vertically, 0.2 mm layers, 4 perimeters.

| z (mm) | feature | dimension |
|---|---|---|
| 0–3 | conical lead-in | Ø9.0 -> Ø12.0 |
| 3–25 | insertion zone | Ø12.0 cylinder |
| 25–28 | flange | Ø26, 3 mm thick |
| 28–58 | grasp zone | hex, 15 mm across flats |
| 58–75 | handle | Ø15, 2 mm top fillet |

The three zones each do a job. The **conical tip** funnels residual lateral error into the slot
mechanically, so the last few millimetres do not have to be seen. The **flange** is both a depth
stop and a crisp visual contact event when it lands on the plate. The **hex grasp zone** is the one
that fixes the new failure mode this design introduces: a plain cylinder spins and tilts in the
SO-100's compliant printed fingers, and a tilted peg will not enter. Flats give planar contact.

Matte filament only. Glossy red specular-highlights to near-white under the makerspace overheads
and the contrast gain is lost.

## Target plate

Reuse the existing yellow plate on its standoffs, or print a 120 x 90 x 25 mm block.

- Slot **15.0 mm wide x 27 mm long**, 22 mm deep blind pocket.
- Mouth chamfered 45 deg x 2.5 mm on all edges.
- Keep it yellow — a red peg against yellow separates by hue, which survives shadow; a black peg
  would merge with its own cast shadow on the plate.
- Paint or print a **black outline 2–3 mm wide, offset 4 mm from the slot edge**. This stays visible
  from overhead when the peg is directly above it, and turns final alignment into a visible 2D
  problem.

Clearance is 3.0 mm diametral on the tight axis (+/-1.5 mm) and ~12 mm of free play along the slot,
so only one lateral axis needs precision. That roughly halves the precision burden versus a round
hole.

### Difficulty ladder

Same hardware, three tolerances — useful as an ablation showing the controller's benefit holds as
the task tightens.

| stage | opening | lateral tolerance |
|---|---|---|
| 1 | slot 15.0 mm | +/-1.5 mm, one axis |
| 2 | slot 13.5 mm | +/-0.75 mm, one axis |
| 3 | round Ø13.5 mm | +/-0.75 mm, both axes |

Collect at stage 1. Do not start tighter.

## Pick stand

50 x 50 x 20 mm, dark grey or black (contrast against the red peg).

- Socket Ø13.0 x 12 mm deep — 1 mm clearance so the lift is easy and the reset is fast.
- Chamfer the socket mouth so a human reset self-seats without looking.
- Move the stand over the existing `u`/`v` randomization grid already used in `robot/eval_positions.csv`.
  Keep the target plate fixed; randomizing both at once is more variation than ~100 episodes can
  cover.

## Recording protocol

- Run `bash robot/camsettings.sh` first, every session. Exposure and white balance reset on replug.
- **Before the full session, record 3–5 episodes and look at the frames.** Confirm the red peg is
  clearly separated from the yellow plate in the overhead view. Red prints come out darker than
  expected and the exposure is locked at 40.
- **Normal speed in transit, slow through the final 10 cm of descent.** This raises the number of
  training frames at the phase that actually fails, and it builds an explicit criticality gradient
  into the data — which is the structure LoopWatt exists to exploit by varying K per phase.
- 100–150 episodes. Under ~100 is thin for an insertion task.
- Reset between episodes: human returns the peg to the stand at the next grid position.

## Sequencing

Run the v2 config retrains on the **v1 data** first (`docs/retrain_brief_v2.md`). They cost no lab
time and they answer the question that has to be settled before a fresh dataset is poured into the
same pipeline: is the training setup trustworthy? Changing the task and the training config at the
same time means a continued failure tells you nothing about which was at fault.
