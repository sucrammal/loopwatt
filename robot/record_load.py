"""lerobot-record with the load-reading follower available as --robot.type=so100_follower_load.

Takes every flag `lerobot-record` takes. The only thing this adds is importing
robot/so_follower_load.py first, which registers the config with draccus so the CLI will
accept the new type name.

No factory patching is needed, unlike runtime/rollout_async.py. make_robot_from_config
falls through to make_device_from_device_class for unknown types, which strips "Config"
off the config class name and looks for the result in the config's own module -- so
SO100FollowerLoadConfig resolves to SO100FollowerLoad with no further help.

  python robot/record_load.py --robot.type=so100_follower_load --robot.port=... ...
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    import robot.so_follower_load  # noqa: F401  (registers "so100_follower_load")

    from lerobot.scripts.lerobot_record import main as record_main

    record_main()


if __name__ == "__main__":
    main()
