r"""TEST 1: do the DEMONSTRATIONS for a free-order LIBERO task actually branch?

WHY THIS DECIDES WHETHER K CAN EVER MATTER. SmolVLA is a flow-matching policy: K is the number of
Euler steps integrating from noise to an action. One Euler step is exact when the probability path is
straight, and rectified-flow-style training makes paths nearly straight when the target distribution
is UNIMODAL given the conditioning -- in which case one step lands on the conditional mean, the mean
IS the mode, and K=1 is as good as K=10. That is the degeneracy we measured on libero_spatial
(K buys +0.28% held-out, `analysis/k_vs_generalization.py`).

K can only matter where the action distribution is genuinely MULTIMODAL and the mean of the modes is
a bad action -- the textbook case being two valid ways around an obstacle whose average drives into
it. `libero_10` contains five tasks whose subgoals are ORDER-FREE, which is the only structural
source of such bimodality in LIBERO:

    KITCHEN_SCENE8_put_both_moka_pots_on_the_stove                 <- two IDENTICAL objects
    LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket
    LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket
    LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket
    LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate

BUT THE LOGICAL STRUCTURE IS NOT ENOUGH. The policy learns from demonstrations. If the human
teleoperator picked up the soup first in all 50 demos, there is no bimodality in the data, the policy
learned one mode, and K stays degenerate on a logically free-order task. **The multimodality has to
be in the DATA.** This script checks that, and it is the cheapest possible gate on the whole
"find a non-degenerate algorithmic knob" line of work: a negative result here saves a day.

RUN TEST 2 FIRST IF YOU ONLY RUN ONE. `analysis/chunk_multimodality.py` asks whether the POLICY's
output is multimodal at the decision state. That is strictly more decisive -- a unimodal policy
output means K is degenerate whatever the demos contain -- and it needs no dataset download. This
script is the follow-up diagnosis for a negative there: was it the data, or was it the training?

THE SIGNAL: WHICH TARGET IS GRASPED FIRST. A free-order task has >=2 grasps per demo, one per
object. Pool the first-grasp positions and the second-grasp positions across demos: their centroids
sit at the two objects. A demo "branched" if its FIRST grasp is nearer the OTHER object's centroid.
Free order means roughly half the demos branch; a fixed order means none do. Grasp onsets are rising
edges of a SUSTAINED close (3 consecutive steps with actions[:, -1] > 0), which defeats a single
spurious blip.

TWO EARLIER SIGNALS WERE TRIED AND BOTH WERE WRONG. Recorded because the second one gave a confident
FALSE POSITIVE and the mistake is instructive:

  * **Clustering the first-grasp positions alone.** 2-means on 50 points in 3-D against a Gaussian
    null. It cannot work: if the order is fixed, all 50 first-grasps are one tight blob and 2-means
    just bisects it. On the moka-pots task it read ratio 0.647 against a null 5th percentile of
    0.572 and a null MEDIAN of 0.650 -- i.e. indistinguishable from a single Gaussian, which is the
    right answer but arrived at with no power to spare.
  * **Clustering the first 40 action deltas (120-D).** This PASSED on the moka-pots task (ratio
    0.752 against a 0.945 null) and was wrong. The 50 demos have 50 DIFFERENT initial object
    placements, so this signal measures variation BETWEEN initial states, not multimodality
    CONDITIONAL ON an observation -- and only the latter bears on K. One Euler step lands on the
    conditional mean, so what matters is whether p(action | this observation) has several modes, not
    whether trajectories differ across scenes. The two signals agreed on only 30/50 demos (60%, i.e.
    chance), which is what exposed it.

MEASURED RESULT, 2026-12-04. Both free-order tasks tested read **0/50 branching demos**, with the
two targets 0.208 m and 0.177 m apart against a ~0.03 m per-axis spread -- 6 to 7 sd of
discriminator room, so these are confident negatives and not underpowered ones:

    KITCHEN_SCENE8_put_both_moka_pots_on_the_stove                      0/50   FIXED ORDER
    LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce  0/50   FIXED ORDER

The teleoperator used one order per task. **So LIBERO's demos contain no order multimodality to
learn, and K will stay degenerate on these tasks however free-order their language looks.** Three
"put both" tasks remain untested but share the collection protocol, so the prior is low. This is the
measured justification for moving to a simulator whose demonstrations are generated
programmatically, where the strategy distribution can be designed rather than hoped for.

GATE, pre-stated: BRANCHES if at least 10% and at most 90% of demos branch. Outside that band the
order is effectively fixed and there is nothing bimodal for the policy to have learned.

RUN: python3 analysis/demo_branching.py sim/datasets/libero_10/*.hdf5
"""

import sys

SUSTAIN = 3          # consecutive closed-gripper commands required to call a grasp onset
BRANCH_LO = 0.10     # the gate band
BRANCH_HI = 0.90
TYPICAL_SD_M = 0.03  # per-axis spread of grasp positions, for reporting discriminator headroom


def grasp_onsets(actions):
    """Rising edges of a sustained gripper-close command. robosuite OSC_POSE: actions[:, -1] > 0."""
    out, closed = [], False
    for i in range(len(actions) - SUSTAIN + 1):
        hot = all(float(actions[i + k][-1]) > 0 for k in range(SUSTAIN))
        if hot and not closed:
            out.append(i)
            closed = True
        elif not hot and float(actions[i][-1]) <= 0:
            closed = False
    return out


def analyse(path):
    import h5py
    with h5py.File(path, "r") as f:
        if "data" not in f:
            print(f"  {path}: no /data group -- not a LIBERO demo file")
            return None
        demos = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[-1]))
        if "ee_pos" not in f["data"][demos[0]].get("obs", {}):
            print(f"  {path}: no obs/ee_pos -- cannot locate grasps")
            return None
        firsts, seconds, counts = [], [], []
        for d in demos:
            g = f["data"][d]
            o = grasp_onsets(g["actions"][:])
            counts.append(len(o))
            ee = g["obs"]["ee_pos"]
            if len(o) >= 1:
                firsts.append([float(v) for v in ee[o[0]][:3]])
            if len(o) >= 2:
                seconds.append([float(v) for v in ee[o[1]][:3]])

    name = path.split("/")[-1].replace("_demo.hdf5", "")
    print(f"\n{name}")
    print(f"  {len(demos)} demos; grasps per demo: "
          f"{dict(sorted({c: counts.count(c) for c in set(counts)}.items()))}")
    if len(seconds) < 0.5 * len(demos):
        print(f"  only {len(seconds)}/{len(demos)} demos have a second grasp -- this is not a "
              f"two-object task, or the detector is failing. Not graded.")
        return None

    mf = [sum(p[k] for p in firsts) / len(firsts) for k in range(3)]
    ms = [sum(p[k] for p in seconds) / len(seconds) for k in range(3)]
    sep = sum((mf[k] - ms[k]) ** 2 for k in range(3)) ** 0.5
    branched = sum(1 for p in firsts
                   if sum((p[k] - ms[k]) ** 2 for k in range(3))
                   < sum((p[k] - mf[k]) ** 2 for k in range(3)))
    frac = branched / len(firsts)

    print(f"  target A (1st-grasp centroid) ({mf[0]:+.3f}, {mf[1]:+.3f}, {mf[2]:+.3f})")
    print(f"  target B (2nd-grasp centroid) ({ms[0]:+.3f}, {ms[1]:+.3f}, {ms[2]:+.3f})")
    print(f"  targets {sep:.3f} m apart = {sep / TYPICAL_SD_M:.0f} sd of discriminator room")
    print(f"  demos whose FIRST grasp is nearer target B: {branched}/{len(firsts)} "
          f"({100 * frac:.0f}%)")
    ok = BRANCH_LO <= frac <= BRANCH_HI
    if ok:
        print(f"  -> BRANCHES. The demos contain two orders, so the policy had something bimodal "
              f"to learn.\n     Proceed to the K sweep on this task (at d=0, so delay does not "
              f"confound).")
    else:
        print(f"  -> FIXED ORDER. No order multimodality in the data, so K will stay degenerate "
              f"here\n     however free-order the task language looks.")
    return ok


def main(paths):
    results = {p: analyse(p) for p in paths}
    graded = {p: v for p, v in results.items() if v is not None}
    print(f"\n{'=' * 78}")
    print(f"  {sum(graded.values())} of {len(graded)} graded tasks branch.")
    if graded and not any(graded.values()):
        print("  -> No task tested contains order multimodality. If the remaining 'put both' tasks\n"
              "     share this collection protocol, LIBERO cannot support a non-degenerate K via\n"
              "     the order-free route, and a simulator with programmatically generated\n"
              "     demonstrations is the right move.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: demo_branching.py <demo.hdf5> [more.hdf5 ...]")
    main(sys.argv[1:])
