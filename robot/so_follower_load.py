"""An SO-100 follower that also records Present_Load, registered as `so100_follower_load`.

Why Present_Load and not Present_Current. Both are in the STS3215 control table, but only
one is populated by this firmware. Measured on our arm (robot/check_present_current.py),
idle versus hand-loaded, peak absolute value per joint:

    joint            Present_Load            Present_Current
    shoulder_pan     0 ->  116  (38 levels)   1 -> 10  (9 levels)
    shoulder_lift    0 ->  112  (30)          1 ->  8  (9)
    elbow_flex       0 ->  228  (38)          1 -> 33  (22)
    wrist_flex       0 ->  164  (35)          1 -> 18  (16)
    wrist_roll       0 ->  132  (31)          1 -> 13  (11)
    gripper          0 ->   80  (11)          0 ->  4  (5)

Present_Current is flat on five of six joints and peaks at 4 on the gripper, which is the
joint that would detect insertion. Present_Load separates cleanly everywhere, and LeRobot
registers a sign-magnitude encoding for it (feetech/tables.py), so direction decodes as
well as magnitude -- pressing into the plate and lifting off it are different events.

What this does to the data. hw_to_dataset_features collapses every non-visual float in
observation_features into one vector, so observation.state becomes 12-dim: six positions
then six loads, in that order. action_features is deliberately left alone and stays 6-dim;
adding load there would corrupt the action space. Existing 6-dim checkpoints cannot
consume a dataset recorded this way, which is the point of recording it -- training 6-dim
against 12-dim on identical episodes is the ablation that tests whether force feedback
fixes the contact-to-inserted step.

Cost: one extra sync_read, p99 2.41 ms against a 33.3 ms loop.
"""

from dataclasses import dataclass
from functools import cached_property

from lerobot.robots.config import RobotConfig
from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower


@RobotConfig.register_subclass("so100_follower_load")
@dataclass
class SO100FollowerLoadConfig(SOFollowerRobotConfig):
    """Identical to so100_follower; the difference is what gets observed."""


class SO100FollowerLoad(SOFollower):
    config_class = SO100FollowerLoadConfig

    # `name` is deliberately NOT overridden. Robot.__init__ builds the calibration path as
    # HF_LEROBOT_CALIBRATION/robots/<name>/<id>.json, and SOFollower sets name = "so_follower"
    # for every variant -- SO100Follower and SO101Follower do not override it either. Setting
    # our own name here pointed at an empty directory, so the arm came up with no calibration
    # registered: sync_read("Present_Position") raised, and had it not raised, recording would
    # have offered to recalibrate and written slot_v3 under a different calibration than v2,
    # making the two datasets quietly incomparable. Calibration belongs to the arm, not to
    # what we choose to observe from it.

    @property
    def _load_ft(self) -> dict[str, type]:
        return {f"{motor}.load": float for motor in self.bus.motors}

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        # Positions first, then loads: this order defines the layout of observation.state,
        # and keeping positions in slots 0-5 means a 6-dim policy can be trained from a
        # 12-dim dataset by slicing, with no re-recording.
        return {**self._motors_ft, **self._load_ft, **self._cameras_ft}

    def get_observation(self) -> dict:
        # Read load BEFORE delegating. The parent reads positions and then captures from
        # both cameras, which takes tens of milliseconds; reading load afterwards would
        # timestamp it a frame away from the state it belongs to. This way the skew
        # between load and position is one sync_read, about 2.4 ms.
        load = self.bus.sync_read("Present_Load", num_retry=self.config.num_read_retries)
        obs = super().get_observation()
        obs.update({f"{motor}.load": val for motor, val in load.items()})
        return obs
