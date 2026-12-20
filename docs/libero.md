# LIBERO

LIBERO runs in its own Python 3.12 / ROS Jazzy environment with the official Panda
robot, task definitions, initial states, physics and reward functions. The 130 tasks
span `libero_spatial`, `libero_object`, `libero_goal`, `libero_10` and `libero_90`.
Task numbers are one-based, in official task order zero:

```bash
kinex-sim prepare libero
kinex-sim tasks list --simulator libero
kinex-sim launch libero/libero-spatial-01 --execution-mode stepped --record ../ros_libero/run
```

`libero` selects `libero/libero-spatial-01`. Preparation is noninteractive and
prepares all 130 tasks; `prepare libero --task libero-spatial-01` narrows it.
Launch never downloads assets. Upstream LIBERO is pinned to
`8f1084e3132a39270c3a13ebe37270a43ece2a01`, with a managed namespace-packaging
patch. The isolated environment pins robosuite 1.4.0, MuJoCo 3.2.3, NumPy 1.26.4
and CPU PyTorch 2.5.1.

## External assets

LIBERO bundles its model assets in Git. Normal preparation stores them in
`.runtime/assets/libero/assets` or under `KINEX_SIM_ASSET_ROOT/libero/assets`.
On a fresh runtime-only build, sparse checkout and a filtered clone omit this
model tree. The asset stage links the shared copy into the generated runtime.

## Graph

Every interface runs on the single `world` node. The table covers `basic` and `osc`.
For absolute `gripper/tcp` targets with grasp and release actions, see [Visual configuration](#visual-configuration).

| Device | Interfaces |
| --- | --- |
| `world` | `world/now`, `world/wait`, `world/stop`, `/clock`, `world/spectator/*` while recording |
| `arm` | `arm/joint_state`, `arm/joint_target`, `arm/stop`; with `--config osc`, `arm/pose_target` and `arm/pose_state` instead of `arm/joint_target` |
| `gripper` | `gripper/joint_state`, `gripper/target`, `gripper/stop` |
| `camera_agentview` | `camera_agentview/{image,camera_info}` |
| `camera_wrist` | `camera_wrist/{image,camera_info}` (native `robot0_eye_in_hand`) |

Managed runs lease separate ROS domains; use `kinex-sim exec RUN_ID -- ...` to join
a run's environment and domain.

```mermaid
flowchart LR
  client[A controller or agent harness] -->|joint or flange pose and gripper targets, stops| world
  client -->|wait / stop| world
  world -->|one native interval| native[LIBERO / robosuite]
  native -->|state, images| world
  world --> recorder[Managed MP4 / ROS bag recorder]
```

## Arm and gripper

The [standard controller](../simulators/libero/libero_adapter/configurations/basic/configuration.py)
and [OSC controller](../simulators/libero/libero_adapter/configurations/osc/configuration.py)
define their own initialization and arm targets. All five [rigs](../simulators/libero/rigs/)
use the same OSC profile patch, preserving each rig's calibrated arm base.

`arm/joint_target` takes a `trajectory_msgs/msg/JointTrajectory` naming
`robot0_joint1` through `robot0_joint7` once each, with position-only points in
radians and strictly increasing `time_from_start` ending within 120 seconds. A
zero header stamp starts now; a nonzero stamp must not lie in the past. A valid
trajectory replaces the active one; invalid ones are logged and ignored, so
verify `arm/joint_state`. Targets outside the native joint limits are rejected.

`gripper/target` (`std_msgs/msg/Float64`) is a `finger_joint1` position from 0
(closed) to 0.04 m (open), half of LIBERO's summed finger travel. Every control
interval the backend steers LIBERO's integrated direction command toward it with
1 mm tolerance, so open and closed are reached reliably while intermediate targets
oscillate by a few millimetres. `gripper/joint_state` reports `finger_joint1`.

Each `stop` (`std_srvs/srv/Trigger`) holds the measured position; the gripper's keeps its
applied grip target, so a held object stays gripped. Commands to a
finished episode are rejected.

## OSC configuration

Upstream LIBERO drives the arm with robosuite's `OSC_POSE` controller, and its policies
emit per-step end-effector deltas. `--config osc` runs that controller with upstream's
configuration unchanged, and the arm takes flange pose targets instead of joint targets:

```bash
kinex-sim setup libero/libero-spatial-01 --config osc --directory ../my-libero-osc
kinex-sim launch libero/libero-spatial-01 --config osc --execution-mode stepped
```

`arm/pose_target` takes a `trajectory_msgs/msg/MultiDOFJointTrajectory` of absolute
`flange` poses in `arm/base` (robosuite's `robot0_right_hand` in `robot0_base`), timed
like joint trajectories and interpolated linearly and by slerp at each 0.05 s step.
`arm/pose_state` reports the measured flange. OSC tracks the gripper's grip site
(`gripper0_grip_site`, the profile's `gripper/tcp`), so each step the backend converts
the flange target to that site and sends upstream's OSC_POSE the delta that reaches it,
from where the site is now. Upstream's clip still limits each step to 5 cm and
0.5 rad per axis, and a target the arm cannot reach is approached, not refused.

A policy trained on upstream's deltas maps onto this closed loop, as robosuite defines
it. Each step's target is the grip site measured with the observation, moved by the
scaled delta and mapped to the flange, timed at one 0.05 s step:

- the position is `p + 0.05 · d[:3]`;
- the rotation is `R(0.5 · d[3:6]) · R`, applied in the world frame.

Accumulating deltas on the previous target instead is a different controller, which
runs ahead when the arm lags. Sent this way, targets reproduce upstream's rollout: the
native suite compares both with an independent upstream OSC environment, to 1e-9.

The episode starts as upstream's evaluation does: five idle OSC actions after the
initial state. Until the arm's first command it idles as upstream's does: the grip
site stays put, and the hand turns onto the orientation goal robosuite's controller
took before the initial state loaded, about a degree. A stop holds the measured flange
pose. The gripper device is the same in both configurations.

## Visual configuration

`--config visual` lets an agent choose an absolute `gripper/tcp` position, the grip
center, from two calibrated RGB images. A feedback controller drives the arm to it.
Use stepped mode to keep the scene still while the agent decides.

```bash
kinex-sim setup libero/libero-spatial-01 --config visual --directory ../workspace_libero_visual --domain-id 83
kinex-sim launch libero/libero-spatial-01 --config visual --execution-mode stepped --domain-id 83
```

The workspace contains device profiles and the gripper's URDF, without saved programs.
The arm exposes `pose_state`, `move` and `stop`. Its default observation, `arm/pose_state`,
publishes a `sensor_msgs/msg/MultiDOFJointState` in `arm/base` each control step: the
`gripper/tcp` position and the `arm/flange` orientation. The action takes the same point.
The arm has no URDF and keeps its joint measurements internal, so Kinex has no TF from
`arm/base` to `arm/flange`; `pose_state` gives it. The gripper retains `joint_state` for
its measured finger opening and `stop`.

The axes of `arm/base` stay fixed as the wrist turns. Use the fixed
`camera_agentview` image for direction.

| Base axis | Positive displacement | Negative displacement |
| --- | --- | --- |
| X | Horizontally toward the camera | Horizontally away from the camera |
| Y | Screen right | Screen left |
| Z | Vertically up | Vertically down |

In Kinex Python, read the current point and send a goal in the same frame.
This example moves to a point 3 cm above the initial position and then returns.

```python
arm = device("arm")
p = (await arm.topic("pose_state").next()).transforms[0].translation
await arm.action("move")(position_m=[p.x, p.y, p.z + 0.03])
await arm.action("move")(position_m=[p.x, p.y, p.z])
```

The three commands are ROS `custom_interfaces/action/Json` actions. A newer
goal on the same device replaces its predecessor. A stop holds the measured pose.
For raw ROS clients in stepped mode, use `world/wait` to advance an action.

- `arm/move` requires `position_m=[x,y,z]` in metres. Supply an optional absolute
  quaternion `orientation_xyzw=[qx,qy,qz,qw]` or keep the orientation measured at
  acceptance. Sending the same point again targets the same location. Old
  `delta_m` and `rotvec_rad` goals are rejected. Refresh older visual workspace
  profiles with `kinex-sim setup` and update callers to use grip-center coordinates.
- Every 0.05 s, the servo measures the grip center, computes a waypoint toward
  the fixed target and sends an OSC_POSE correction. The waypoint budget is
  4 cm per tick, shared between translation and rotation. Long moves keep their
  original destination. Choose intermediate points for clearance around obstacles.
  Feedback gives `position_error_m`, `orientation_error_rad` and `steps`. The
  result adds the measured `pose` as `[x,y,z,qx,qy,qz,qw]` and `stop_reason`.
  Success requires being within 2 mm and 0.035 rad (`reached`). The controller
  aborts and holds on `stalled`, `diverging`, `max_steps` (80 steps, 4 s) or
  interruption (`ended`).
- `gripper/grasp` and `gripper/release` take `{}`. They steer from measured finger
  travel and report `opening` (0 closed, 1 open) and `steps`. They finish within
  3% of the requested end (`reached`), on a stall, or after 24 steps (`late`).
  A stalled close counts as completed, a stalled release aborts. A completed
  close alone cannot confirm a grasp. Lift a little and inspect the new images.

The [profile patch](../simulators/libero/libero_adapter/configurations/visual/profiles.yaml)
keeps the rig's devices and calibration: mount transforms, the `gripper/base` and
`gripper/tcp` frames, the gripper's URDF and camera intrinsics. It removes the arm's
URDF and joint interfaces, declares `arm/flange` by name for the gripper and wrist
camera, and names each frame its texts use. The graph serves no target topics,
observation `camera_info` or camera geometry services; the intrinsics are in the profiles.
Spectator recordings retain dimensions and timestamps with zero calibration matrices.
The controller uses proprioception internally. The agent closes the visual loop
between calls. Physics, initialization and evaluation follow `osc`.

## Episode timing

Each action interval advances 0.05 simulation seconds (25 MuJoCo substeps).
Stepped mode advances only during `world/wait`; realtime mode advances on its
own and a wait observes elapsed time. See the shared [wait semantics](README.md).

The episode starts from an official initial state: seed k loads the task's initial state k
(modulo its 50), the one upstream's evaluation gives its episode k
(`libero/lifelong/metric.py`). Five native initialization intervals hold the initial arm
pose and finger position before the episode's public clock and step counter start at
zero. Under `osc` and `visual` they are upstream's five idle OSC actions.

Episodes are scored as upstream's evaluation scores them:

- **Step limit:** a stepped episode ends after upstream's evaluation horizon of 600 steps
  (`libero/configs/eval/default.yaml`), every task's catalog `max_steps`; a realtime run has none.
- **Success:** each step's success is `env.step`'s own `done`, the BDDL goal on the
  kinematics the step leaves, as upstream reads it; reward is the same sparse value.
- **Judging:** `kinex-sim judge RUN_ID` reports them. `--early-stop` ends the episode at
  the first success, as the evaluator's `done` does. LIBERO has no failure termination.

The [task description](devices.md#task-description)'s `instruction` is the suite task's
language, which upstream's evaluation embeds for its policy (`libero/lifelong/evaluate.py`):
`Task.language`, read from the BDDL file's name, as in "pick up the black bowl between the
plate and the ramekin and place it on the plate".

## Cameras, recording and demo

Observation cameras are 256×256 RGB in frames `camera_agentview/base` and
`camera_wrist/base`, with principal point `(width-1)/2, (height-1)/2`. Images are
rendered at 30 Hz of simulation time only while subscribed, and at once for a new
subscriber, also while the world is paused; reading never advances time. The
calibrated camera frames are in the profiles. The graph publishes no TF.

With `--record`, spectator views render the native `agentview` and
`robot0_eye_in_hand` cameras at 960×720 and 10 Hz into `third_person.mp4` and
`wrist.mp4`; `--record-type bag` or `both` adds a ROS bag. Without `--record`
no spectator is rendered. Stop a detached run with `kinex-sim stop RUN_ID` to
finalize files. Recording never advances a paused world.

```bash
kinex-sim demo libero --record ../ros_libero/demo
kinex-sim demo libero --execution-mode realtime
kinex-sim demo libero --config visual --execution-mode stepped
```

The finite ROS-only demo moves the arm out and back (with `--config osc`, it lifts the
flange 3 cm by pose and back, with `visual` it sends absolute `gripper/tcp` goals), closes and opens the gripper,
and checks both observation cameras. It reports measurements as JSON and shuts
down the graph. It is a control test, not a task-solving policy.

Installed source lives in `.runtime/libero`, model assets in
`.runtime/assets/libero`, and the ROS workspace in `.workspaces/libero`.
Robosuite's shared `/tmp/robosuite.log` is disabled by preparation, so native
logs follow the managed run's stdout/stderr.
