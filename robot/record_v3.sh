#!/usr/bin/env bash
# Teleop collection for scene v3: same task as v2 (pick up the block, insert it into the
# slot), recorded with Present_Load from all six servos alongside position.
#
#   EPISODES=3 bash robot/record_v3.sh              # first pass, then check before committing
#   EPISODES=30 RESUME=true bash robot/record_v3.sh # continue into the same dataset
#
# Why v3 is a separate dataset and not more v2 episodes. observation.state goes from 6 dims
# to 12 -- six positions, then six loads -- so a 6-dim checkpoint cannot read it and the two
# cannot be concatenated. Positions stay in slots 0-5 on purpose, so a 6-dim policy can still
# be trained from v3 by slicing: that is the ablation that asks whether force feedback fixes
# the contact-to-inserted step, on identical episodes.
#
# Present_Current was measured on this arm and is dead -- flat on five of six joints, peaking
# at 4 on the gripper. Present_Load separates cleanly on all six and carries a sign. See
# robot/check_present_current.py for the measurement and robot/so_follower_load.py for how it
# reaches the dataset.
#
# Runs in ~/lerobot/.venv (py3.12), NOT ~/lw310. lw310 exists for the GPU torch wheel and is for
# inference; recording and teleop live in the stock LeRobot env.
#
# Nothing is pushed to the Hub: push_to_hub=false, because no HF token is kept on this board. The
# dataset lands in ~/.cache/huggingface/lerobot/<repo_id> and gets pushed from the Mac later.
#
# no_stamp=true matters: without it lerobot-record appends a timestamp to the repo_id, so every
# invocation starts a fresh dataset and RESUME has nothing to resume into.
set -euo pipefail

REPO_ID=${REPO_ID:-loopwatt/loopwatt_slot_v3}
ROBOT_TYPE=${ROBOT_TYPE:-so100_follower_load}   # so100_follower for the old 6-dim behaviour
EPISODES=${EPISODES:-3}
EPISODE_S=${EPISODE_S:-35}
RESET_S=${RESET_S:-12}
RESUME=${RESUME:-false}
TASK=${TASK:-"Pick up the yellow block and insert it into the slot"}

# LeRobotDataset.resume refuses root=None: with no explicit root it would write into the
# revision-safe Hub snapshot cache and corrupt it (lerobot_dataset.py:943). Passing the path
# explicitly is also what a fresh run resolves to, so this is set unconditionally.
ROOT=${ROOT:-$HOME/.cache/huggingface/lerobot/$REPO_ID}

# Serial by id, not /dev/ttyACM*, which swaps with plug order. Mapping confirmed by enumeration
# time: ...5970 was already present and was the follower during the rollout; ...58FA appeared when
# the leader was plugged in. If the leader does not drive the arm, swap these two.
FOLLOWER=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5970072854-if00
LEADER=/dev/serial/by-id/usb-1a86_USB_Single_Serial_58FA092275-if00

# Camera by id for the same reason, and getting front/wrist backwards silently ruins a dataset.
# docs/setup/camera_settings.txt is authoritative: front is the overhead "USB Camera".
F=/dev/v4l/by-id/usb-USB_Camera_USB_Camera_20250807114148-video-index0
W=/dev/v4l/by-id/usb-Innomaker_Innomaker-U20CAM-1080p-S1_SN0001-video-index0

VENV=$HOME/lerobot/.venv
HERE=$(cd "$(dirname "$0")" && pwd)

for p in "$FOLLOWER" "$LEADER" "$F" "$W"; do
  [ -e "$p" ] || { echo "missing device: $p" >&2; exit 1; }
done

# Exposure and white balance reset on every replug and reboot. An unlocked overhead camera went to
# mean luma 245 of 255 against the 100 it was recorded at, which is invisible until a policy fails.
bash "$HERE/camsettings.sh"

echo
echo "repo_id   $REPO_ID   (local only, push_to_hub=false)"
echo "robot     $ROBOT_TYPE"
echo "episodes  $EPISODES x ${EPISODE_S}s, ${RESET_S}s reset, resume=$RESUME"
echo "task      $TASK"
echo
echo "end each episode with the right arrow the moment the block seats -- the time limit is"
echo "generous so a slow demo is never truncated, not so episodes trail after the insertion."
echo
echo "during recording:  right arrow = end episode early    left arrow = redo last episode"
echo "                   escape      = stop the session"
echo

exec "$VENV/bin/python" "$HERE/record_load.py" \
  --robot.type="$ROBOT_TYPE" \
  --robot.port="$FOLLOWER" \
  --robot.id=my_follower \
  --robot.cameras="{ front: {type: opencv, index_or_path: $F, width: 640, height: 480, fps: 30, fourcc: MJPG}, wrist: {type: opencv, index_or_path: $W, width: 640, height: 480, fps: 30, fourcc: MJPG}}" \
  --teleop.type=so100_leader \
  --teleop.port="$LEADER" \
  --teleop.id=my_leader \
  --dataset.repo_id="$REPO_ID" \
  --dataset.root="$ROOT" \
  --dataset.single_task="$TASK" \
  --dataset.fps=30 \
  --dataset.num_episodes="$EPISODES" \
  --dataset.episode_time_s="$EPISODE_S" \
  --dataset.reset_time_s="$RESET_S" \
  --dataset.no_stamp=true \
  --dataset.push_to_hub=false \
  --resume="$RESUME" \
  --display_data=false \
  --play_sounds=false
