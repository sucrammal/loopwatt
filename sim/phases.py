"""Task phase from ground-truth simulator state.

On the real rig there is no reliable phase detector -- that is what blocked G3, and a phase-aware
controller cannot switch on a phase it cannot name. In sim the object poses are observable
exactly, so a phase is a predicate over state rather than a classifier that has to be trained and
trusted. That is one of the larger reasons the pivot is worth doing.

FIRST PASS. The thresholds below are geometric guesses. Validate them by dumping labelled frames
before any number computed per phase is quoted: a mislabelled boundary moves energy between phases
without changing the total, which is invisible in aggregate and wrong in every per-phase table.

Phases follow the real rig's six so the two are comparable:
  reach -> grasp -> transport -> place -> release -> retreat
('place' is the real rig's 'insert'; the sim task is a place-on, so it is named for what it does.)
"""

import numpy as np

# Gripper aperture = qpos[0] - qpos[1]. MEASURED on libero_spatial[0] rather than assumed: the
# Panda's two finger joints are symmetric and opposite, so qpos reads [+0.0387, -0.0387] fully
# open (aperture 0.078) and [+0.0008, -0.0006] closed (aperture 0.0015). The first pass used
# 0.05, which labels a HALF-OPEN gripper as closed -- at mid-reach the aperture passes through
# 0.032 and 0.042, both under that threshold. 0.02 sits clear of the open value and well above
# the closed one.
CLOSED_APERTURE = 0.02
# MEASURED on libero_spatial[0], seed 1000, episode 0 -- a trajectory that succeeds in 81 steps.
# While the bowl is held, eef-to-object settles at 0.062 m, because the bowl's centre sits inside
# and below the closed fingers. The first pass used 0.06, missing it by 2 mm, and `holding` was
# therefore NEVER true: every step of every episode came back "reach". 0.08 clears the held
# distance while still excluding a gripper that closed on nothing (seed 1001 closes empty and
# oscillates at 0.089-0.197).
NEAR_OBJECT_M = 0.08      # eef-to-object distance that counts as "at" the object
LIFTED_M = 0.03           # height above resting z that counts as picked up; held z is +0.107
# The bowl starts only 0.117 m from the plate on this task, so 'transport' is inherently short
# here -- it is a place-on with the target already nearby, not a long carry.
AT_TARGET_M = 0.08        # planar distance to the target that counts as "over" it

PHASES = ["reach", "grasp", "transport", "place", "release", "retreat"]


class PhaseLabeler:
    """Stateful because 'release' and 'retreat' are only distinguishable by history.

    Both have an open gripper and the object at the target; what separates them is whether the
    gripper has finished opening. A stateless predicate collapses them.
    """

    def __init__(self, object_key: str, target_key: str):
        self.obj = object_key
        self.tgt = target_key
        self.rest_z = None
        self.has_held = False
        self.has_lifted = False

    def reset(self):
        self.rest_z = None
        self.has_held = False
        self.has_lifted = False

    def __call__(self, obs) -> str:
        obj_pos = np.asarray(obs[f"{self.obj}_pos"])
        tgt_pos = np.asarray(obs[f"{self.tgt}_pos"])
        if self.rest_z is None:
            self.rest_z = float(obj_pos[2])

        g = np.asarray(obs["robot0_gripper_qpos"])
        aperture = float(g[0] - g[1])
        d_obj = float(np.linalg.norm(obs[f"{self.obj}_to_robot0_eef_pos"]))
        d_tgt = float(np.linalg.norm(obj_pos[:2] - tgt_pos[:2]))
        lifted = float(obj_pos[2]) - self.rest_z > LIFTED_M
        holding = aperture < CLOSED_APERTURE and d_obj < NEAR_OBJECT_M

        if holding:
            self.has_held = True
            # `lifted` is a latch, not an instantaneous test. Once the bowl is set down on the
            # plate it is no longer above its resting height, so an instantaneous test sends the
            # label back to 'grasp' at the very moment the task is being completed -- every
            # successful episode ended `place -> grasp`. Phases are monotone in progress.
            self.has_lifted = self.has_lifted or lifted
            if not self.has_lifted:
                return "grasp"
            return "place" if d_tgt < AT_TARGET_M else "transport"

        if not self.has_held:
            return "reach"
        # Held it at some point and is not holding it now: either letting go or backing off.
        return "release" if d_obj < NEAR_OBJECT_M else "retreat"


def inner(env):
    """Unwrap to whatever actually owns `_get_observations`.

    The stack is lerobot's `LiberoEnv` -> LIBERO's `OffScreenRenderEnv` (a `ControlEnv`, which
    holds the real env as `.env`) -> the robosuite task env. Only the last one has the raw
    observation with object poses, and the depth of the stack is not something to hardcode.
    """
    for _ in range(4):
        if hasattr(env, "_get_observations"):
            return env
        env = getattr(env, "_env", None) or getattr(env, "env", None)
        if env is None:
            break
    raise SystemExit("could not find the robosuite env that owns _get_observations")


def keys_for(env) -> tuple[str, str]:
    """Guess (object, target) observation prefixes from what the scene actually publishes.

    Returns the first movable object and the first plausible target. Explicit keys beat this --
    it exists so a new task runs at all, not so the guess goes unexamined.
    """
    env = inner(env)
    # `_to_robot0_eef_pos` keys also end in `_pos`, so a naive filter admits them as objects --
    # and because one of them contains "bowl", the first pass selected
    # `akita_black_bowl_1_to_robot0_eef` as the TARGET and measured distance to a relative
    # displacement vector. Exclude anything relative, not just the robot's own keys.
    names = sorted({k[: -len("_pos")] for k in env._get_observations()
                    if k.endswith("_pos") and not k.startswith("robot0") and "_to_" not in k})
    if not names:
        raise SystemExit("no object poses in the observation; pass the keys explicitly")
    # Containers are targets; the thing being moved is not. Prefer a real container, and never
    # return the object as its own target.
    containers = [n for n in names if any(t in n for t in ("plate", "basket", "tray"))]
    obj = next((n for n in names if n not in containers), names[0])
    tgt = next((t for t in containers if t != obj), None)
    if tgt is None:
        raise SystemExit(f"no container-like target among {names}; pass the keys explicitly")
    return obj, tgt
