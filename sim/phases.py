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

# Gripper aperture = qpos[0] - qpos[1]; the shipped normalizer stats put the fingers at +/-0.027,
# so fully open is ~0.08 and closed on an object is well under 0.05.
CLOSED_APERTURE = 0.05
NEAR_OBJECT_M = 0.06      # eef-to-object distance that counts as "at" the object
LIFTED_M = 0.03           # height above resting z that counts as picked up
AT_TARGET_M = 0.10        # planar distance to the target that counts as "over" it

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

    def reset(self):
        self.rest_z = None
        self.has_held = False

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
            if not lifted:
                return "grasp"
            return "place" if d_tgt < AT_TARGET_M else "transport"

        if not self.has_held:
            return "reach"
        # Held it at some point and is not holding it now: either letting go or backing off.
        return "release" if d_obj < NEAR_OBJECT_M else "retreat"


def keys_for(env) -> tuple[str, str]:
    """Guess (object, target) observation prefixes from what the scene actually publishes.

    Returns the first movable object and the first plausible target. Explicit keys beat this --
    it exists so a new task runs at all, not so the guess goes unexamined.
    """
    names = sorted({k[: -len("_pos")] for k in env._get_observations() if k.endswith("_pos")
                    and not k.startswith("robot0")})
    if not names:
        raise SystemExit("no object poses in the observation; pass the keys explicitly")
    targets = [n for n in names if any(t in n for t in ("plate", "basket", "tray", "bowl"))]
    obj = names[0]
    tgt = next((t for t in targets if t != obj), names[-1])
    return obj, tgt
