r"""Actuator energy from simulated joint torques and velocities -- the H4 half of E_succ.

H4 (proposal): "A meaningful share of savings comes from fewer or shorter attempts, so SoC-only
accounting misranks configurations." It has never been testable. The real rig has no INA260 shunt,
so actuator energy was unmeasured, and P2 dropped H4 entirely. MuJoCo reports exact joint torque
and velocity every step, so sim is the first place it can be measured at all.

WHY THIS MATTERS FOR LOOPWATT, not just for completeness:

  A stalled arm burns actuator power while burning no motion. When the policy misses a chunk
  deadline the arm holds its last commanded pose. Velocity is zero, so mechanical power is zero --
  but holding a load against gravity needs current, and current costs I^2 R whether or not anything
  moves. SoC-only accounting scores that stall as free. It is not.

  That is the same mechanism as the deadline coupling, arriving through the actuators instead of
  through the SoC, and it pushes the same direction: configurations that miss deadlines are worse
  than the compute numbers alone say. If H4 holds, the (K, T_a) optimum under compute+actuator
  energy differs from the optimum under compute alone.

SCOPE: A CORRELATED PROXY, NOT A REPLICA

  This is not trying to be a 1:1 model of the SO-100's servos, and it does not need to be. The
  claim under test is that actuator energy changes which configuration wins -- a question about
  RANKING. A metric that tracks real actuator draw monotonically answers it; exact watts are not
  required and the model gets refined as calibration data arrives.

  So `e_actuator_j` is emitted directly, using DEFAULT_SPEC, and is the number to use. The four
  raw integrals are logged beside it so the constants can be re-weighted later without rerunning
  a single episode:

      E_mech     J        sum of max(0, tau * omega) * dt     -- useful mechanical work
      E_brake    J        sum of max(0, -tau * omega) * dt    -- dissipated resisting motion
      S_tau2     N^2m^2s  sum of tau^2 * dt                   -- the copper-loss integral
      t_active   s        episode duration                    -- the quiescent integral

  Electrical energy is then an ANALYSIS-time choice, applied post hoc without rerunning anything:

      E_actuator = E_mech / eta  +  S_tau2 * R / kt^2  +  n_joints * P_quiescent * t_active
                   \__________/     \________________/     \_____________________________/
                    mechanical       copper (I^2 R)          electronics, paid while powered

  This follows the repo rule that raw measurements are the provenance record and corrections live
  in analysis. It also means one rollout set survives recalibration.

CALIBRATING IT FOR REAL

  The STS3215 reports present current and present voltage over the bus, so kt, R and P_quiescent
  can be fitted on the real SO-100 rather than taken from a datasheet: command a known hold torque
  at zero velocity to isolate R/kt^2 and P_quiescent, then sweep velocity under load for eta.
  Until that is done, every preset below is an ESTIMATE and labelled as one.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ServoSpec:
    """Electrical constants at the JOINT (i.e. after gearing), not at the motor."""
    name: str
    kt: float            # N*m per A
    resistance: float    # ohm
    p_quiescent: float   # W per joint, drawn whenever the bus is powered
    efficiency: float    # mechanical transmission efficiency, 0..1
    measured: bool       # False = datasheet or guess. Never report watts from an estimate
                         #         without saying so.


# Datasheet-derived, NOT measured: 12 V, ~30 kgf*cm stall (2.94 N*m) at ~2.7 A stall
# => kt ~ 2.94/2.7, R ~ 12/2.7. Quiescent is a guess for the control board.
STS3215 = ServoSpec("sts3215_estimated", kt=1.09, resistance=4.44,
                    p_quiescent=0.7, efficiency=0.6, measured=False)

# Franka does not publish winding constants. These put the three terms in the same order of
# magnitude so the sum tracks real draw; they are not fitted. Good enough to rank configurations,
# which is all H4 asks.
PANDA_NOMINAL = ServoSpec("panda_nominal", kt=20.0, resistance=1.0,
                          p_quiescent=2.0, efficiency=0.8, measured=False)

# What the rollout uses unless told otherwise. The sim robot is a Panda, so the Panda constants
# keep the number internally consistent with the torques it is computed from.
DEFAULT_SPEC = PANDA_NOMINAL


class ActuatorEnergy:
    """Accumulates the four raw integrals, overall and per phase."""

    def __init__(self, dt: float):
        self.dt = dt
        self.total = _Acc()
        self.by_phase: dict[str, _Acc] = {}

    def add(self, tau: np.ndarray, qvel: np.ndarray, phase: str = "", stalled: bool = False):
        """One control step. tau and qvel are per-joint, same order, SI units."""
        p = tau * qvel
        acc = self.total
        for a in (acc, self.by_phase.setdefault(phase, _Acc())):
            a.e_mech += float(np.clip(p, 0, None).sum()) * self.dt
            a.e_brake += float(np.clip(-p, 0, None).sum()) * self.dt
            a.s_tau2 += float((tau ** 2).sum()) * self.dt
            a.t_active += self.dt
            a.steps += 1
            a.stall_steps += int(stalled)

    def phase_energy(self, spec: ServoSpec = None, n_joints: int = 0) -> dict[str, tuple]:
        """(electrical energy J, seconds, stall steps) per phase, same model as `e_actuator_j`.

        `by_phase` has been accumulated since this module was written and nothing ever passed a
        phase, so every per-phase figure was silently landing in the "" bucket. It is fed now
        because H4 makes a specifically PHASE-dependent claim -- a closed gripper holding a load
        is stall current for the whole transport, zero velocity and nonzero draw -- and the only
        way to see that is per phase. Power (J/s) is the comparable quantity across phases of
        very different duration, so the seconds come back alongside the joules.
        """
        spec = spec or DEFAULT_SPEC
        out = {}
        for ph, acc in self.by_phase.items():
            row = acc.as_row("")
            e = electrical_energy(row, spec, n_joints or 1, "")["e_actuator_j"]
            # s_tau2 and e_mech come back too, and they are the point. The electrical model is
            # e_mech/eta + s_tau2*R/kt^2 + n_joints*P_quiescent*t, and the quiescent term is
            # proportional to TIME -- so if it dominates, per-phase power is flat by construction
            # and says nothing about the robot. H4's claim is about the s_tau2 (I^2 R) term: a
            # closed gripper holding a load draws current at zero velocity, so it shows up in
            # s_tau2 and not in e_mech. Reporting the raw integrals per phase keeps the
            # decomposition an analysis-time choice, as the repo rule requires.
            out[ph] = (e, acc.t_active, acc.stall_steps, acc.s_tau2, acc.e_mech)
        return out

    def as_row(self, prefix: str = "", spec: ServoSpec = None, n_joints: int = 0) -> dict:
        """Raw integrals plus the one number to actually use."""
        row = self.total.as_row(prefix)
        spec = spec or DEFAULT_SPEC
        e = electrical_energy(row, spec, n_joints or 1, prefix)
        row[f"{prefix}e_actuator_j"] = round(e["e_actuator_j"], 4)
        row[f"{prefix}servo_spec"] = spec.name
        return row


@dataclass
class _Acc:
    e_mech: float = 0.0
    e_brake: float = 0.0
    s_tau2: float = 0.0
    t_active: float = 0.0
    steps: int = 0
    stall_steps: int = 0

    def as_row(self, prefix: str = "") -> dict:
        return {f"{prefix}{k}": round(v, 6) if isinstance(v, float) else v
                for k, v in (("e_mech_j", self.e_mech), ("e_brake_j", self.e_brake),
                             ("s_tau2", self.s_tau2), ("t_active_s", self.t_active),
                             ("steps", self.steps), ("stall_steps", self.stall_steps))}


def electrical_energy(row: dict, spec: ServoSpec, n_joints: int, prefix: str = "") -> dict:
    """Turn the raw integrals into joules under one calibration. Analysis-time, reversible."""
    e_mech = row[f"{prefix}e_mech_j"] / spec.efficiency
    e_copper = row[f"{prefix}s_tau2"] * spec.resistance / (spec.kt ** 2)
    e_quiet = n_joints * spec.p_quiescent * row[f"{prefix}t_active_s"]
    return {"e_mech_j": e_mech, "e_copper_j": e_copper, "e_quiescent_j": e_quiet,
            "e_actuator_j": e_mech + e_copper + e_quiet, "spec": spec.name,
            "measured": spec.measured}


def joint_indexes(env):
    """Arm + gripper velocity indexes for robot 0, in MuJoCo's qvel ordering.

    The gripper is included deliberately: a closed gripper holding an object is a sustained stall
    current for the whole transport phase, which is one of the larger phase-dependent actuator
    terms and exactly the kind of thing SoC-only accounting cannot see.
    """
    r = env.robots[0]
    idx = list(r._ref_joint_vel_indexes)
    idx += list(getattr(r, "_ref_gripper_joint_vel_indexes", []))
    return np.array(idx, dtype=int)


def read_tau_qvel(env, idx):
    """Joint torques and velocities this step.

    qfrc_actuator is the generalized force the actuators applied, which for hinge joints is the
    joint torque -- the quantity a servo's current is proportional to.
    """
    d = env.sim.data
    return np.asarray(d.qfrc_actuator)[idx].copy(), np.asarray(d.qvel)[idx].copy()
