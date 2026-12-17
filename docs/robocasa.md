# RoboCasa

RoboCasa runs in its own Python 3.12 / ROS Jazzy environment with the official
RoboCasa365 kitchens, tasks, success predicates and PandaOmron mobile manipulator: a
Franka Panda on a lift torso on an Omron holonomic base. The catalog holds all 365
tasks (65 atomic, 300 composite), including upstream's 300 training and 50 evaluation
tasks; a run's flags select the kitchen and objects (see
[Scenes](#scenes-split-layout-and-style)). By default the arm and torso take absolute joint targets and the
gripper grip targets on topics: the basic configuration, which `--config basic` and `--config default` select too
(see [Basic configuration](#basic-configuration)). The cameras are RGB-D. `--config handcrafted` runs upstream's own
composite controller, with an operational-space arm: the arm and gripper take goals, the arm's
`move` stepping the gripper's TCP to a pose and the gripper's `grasp` and `release` running the fingers (see
[Handcrafted configuration](#handcrafted-configuration)), and the rig ships `kinex.lib.perception` (see [Perception library](#perception-library)).
`--config hexashell` gives every actuator HexaShell's goals instead, with two function libraries (see
[HexaShell configuration](#hexashell-configuration)), and `--config v10` is basic with a tool and skill library in
the workspace (see [v10 configuration](#v10-configuration)):

```bash
kinex-sim prepare robocasa
kinex-sim tasks list --simulator robocasa
kinex-sim launch robocasa/pick-place-counter-to-cabinet --execution-mode stepped --record ../ros_robocasa/run
kinex-sim launch robocasa/pick-place-counter-to-cabinet --config handcrafted --execution-mode stepped
kinex-sim launch robocasa/pick-place-counter-to-cabinet --config hexashell --execution-mode stepped
kinex-sim launch robocasa/pick-place-counter-to-cabinet --config v10 --execution-mode stepped
```

`robocasa` selects `robocasa/pick-place-counter-to-cabinet`; task IDs are the
kebab-cased native class names, which also resolve as bare names. Upstream RoboCasa
is pinned to `8471065f52d088a0070d310c0d6ed599d099089e` and robosuite to
`5ce6643f3092639d08f7b0f90ed1c6a84f50552c` (1.5.2), exported into the same
generated tree. Four patches make object models load from a private temporary
file instead of writing into the shared asset cache, make counter placement
regions deterministic per seed, and let robosuite's EGL renderer take a CUDA mask
of GPU UUIDs: it renders on the GPU of the mask's first UUID, and an explicit
`MUJOCO_EGL_DEVICE_ID`, an EGL index, still overrides the mask. The environment
pins NumPy 2.2.5 and MuJoCo 3.3.1, which RoboCasa asserts; its learning and
teleoperation extras (torch, LeRobot) are not installed.

## Assets

Every task samples kitchens from the fixture, texture and generative-texture
archives and objects from the objaverse, lightwheel and aigen registries, so one
preparation mounts all six upstream archives (about 23 GB) for every task. They are
cached once under `.runtime/assets/robocasa` and linked into
`.runtime/robocasa/robocasa/models/assets`, beside the files upstream tracks there;
ABC mounts the objaverse and lightwheel packs from the same cache. Upstream
publishes no checksums. With `KINEX_SIM_ASSET_SEED=DIR`, extracted archives at
`DIR/robocasa/<root>/` (`textures`, `generative_textures`, `fixtures`, `objaverse`,
`aigen_objs`, `lightwheel`) are verified file by file against their sha256
receipts `DIR/robocasa/<archive>.json` and moved into the cache:

```bash
KINEX_SIM_ASSET_SEED=DIR kinex-sim prepare robocasa
```

## Graph

| Device | Type | Interfaces |
| --- | --- | --- |
| `world` | world | `world/now`, `world/wait`, `world/stop`, `/clock`, `world/spectator/*` while recording |
| `base` | locomotion | `base/velocity`, `base/odometry`, `base/stop` |
| `torso` | joint | `torso/joint_state`, `torso/joint_target`, `torso/stop` |
| `arm` | joint | `arm/joint_state`, `arm/joint_target`, `arm/stop`; with `--config handcrafted`, `arm/pose_state` and `arm/move` (action) instead of `arm/joint_target` |
| `gripper` | gripper | `gripper/joint_state`, `gripper/target`, `gripper/stop`; with `--config handcrafted`, `gripper/grasp` and `gripper/release` (actions) instead of `gripper/target` |
| `camera_left`, `camera_right`, `camera_wrist` | rgbd | `<camera>/{image,depth,camera_info}` |

With `--config hexashell` every actuator serves HexaShell's goals instead
([HexaShell configuration](#hexashell-configuration)):

| Device | Type | Interfaces |
| --- | --- | --- |
| `base` | locomotion | `base/odometry`, `base/drive` (action), `base/stop` |
| `torso` | joint | `torso/joint_state`, `torso/move` (action), `torso/stop` |
| `arm` | joint | `arm/joint_state` with effort, `arm/pose_state`, `arm/move` and `arm/push` (actions), `arm/stop` |
| `gripper` | gripper | `gripper/joint_state`, `gripper/grasped`, `gripper/grasp` and `gripper/release` (actions), `gripper/stop` |

The cameras are upstream's `robot0_agentview_left`, `robot0_agentview_right` (on
the torso lift) and `robot0_eye_in_hand`. The rig's frames chain the robot:
`torso` mounts on `base:base`, the arm on `torso:top` and the gripper and wrist
camera on `arm:flange`. The base is an unlocalized root; nothing relates it to
`world`.

## Base, torso, arm and gripper

All parts use upstream's controllers at its 20 Hz control rate. By default, the
[basic configuration](#basic-configuration), the arm and torso are robosuite's
`JOINT_POSITION` on absolute targets. The rest of this section describes the handcrafted
configuration, `--config handcrafted`, which runs upstream's composite controller as its
`create_env` loads it (`default_pandaomron.json`), unchanged: `OSC_POSE` for the arm and
`JOINT_POSITION` on delta input for the torso, with the native base and gripper commands.
Each step the backend turns the arm's flange pose (its goal's waypoint, or the pose it
holds) and the torso's target into the deltas that reach them, which upstream's
controllers then take as a policy's. The base is the same in both.

- `base/velocity` (`geometry_msgs/msg/Twist`) carries upstream's normalized base
  action: `linear.x`, `linear.y` and `angular.z` in [-1, 1], in the body frame (the
  native kitchen controller already rotates them by the base's heading). Other
  fields must be zero. The base stops 0.5 s of world
  time after the last twist, so re-send to keep moving; `base/stop` commands zero.
  `base/odometry` (`nav_msgs/msg/Odometry`) reports the measured body twist in m/s
  and rad/s at the chassis origin (21 cm ahead of the yaw axis) in `base/base`, and
  the planar pose relative to the episode start in `base/odom`.
- The arm is commanded by flange poses in `arm/base` (robosuite's `robot0_right_hand` in
  `robot0_link0`, the frame upstream's OSC works in), which its `move` goals give
  ([Handcrafted configuration](#handcrafted-configuration)). `arm/pose_state` reports the measured flange, and `arm/joint_state`
  the joints `robot0_joint1..7` (radians). OSC tracks the grip site
  (`gripper0_right_grip_site`), so the backend converts each flange pose to that site and
  sends `OSC_POSE` the delta that reaches it. Upstream's clip still limits each step to
  5 cm and 0.5 rad per axis, and a pose the arm cannot reach is approached, not refused:
  the kitchen's cabinets stop the arm as they stop upstream's.
- `torso/joint_target` takes position-only `JointTrajectory` points for
  `mobilebase0_joint_torso_height` (metres, 0 to 0.34), as for the other simulators.
  Each step the backend sends upstream's torso controller the delta from the measured
  lift to the target, which its clip limits to 5 cm.
- The gripper's grip joint is robosuite's integrated gripper command from -1 (open) to
  +1 (closed), which its `grasp` and `release` goals command (`gripper/target` in
  basic). Every control step the backend moves it by the native 0.2 toward the target
  while that gets strictly closer, so -1 and +1 are reached exactly within 10 steps; a
  native policy's gripper action `a` maps to the target `sign(a)`.
  `gripper/joint_state` reports this command, not the measured fingers: the URDF
  fingers mimic the position their actuators are commanded to, so a closed grip may be
  stalled on an object. The goals judge the measured fingers instead. The command
  starts at 0, where upstream's reset leaves it.
- **Base mode.** Upstream's action ends with a mode flag, its policies' `control_mode`.
  In base mode the arm's goal moves from its previous goal, which keeps the hand where
  it is in the moving arm base; in arm mode it moves from where the hand is. No device
  carries the flag, so Kinex-Sim runs base mode exactly while the base's velocity
  command is nonzero, as upstream's demonstrations switch to it to drive. The arm's
  delta is then from its previous target, so a move the clip cut short resumes once
  the base stops. A policy step in base mode with a zero base action runs here as an
  arm-mode step.
- **Policies.** A policy trained on upstream's actions maps onto flange pose targets, one
  per 0.05 s step, as the native suite gives them to the backend (no device takes them on
  a topic). The arm's target is the grip site measured in `arm/base` (in base
  mode, the previous target) moved by the scaled delta, `p + 0.05 · d[:3]` and
  `R(0.5 · d[3:6]) · R`, and mapped to the flange. The torso's is the measured lift plus
  `0.05 · d`, the base's twist is the base action, and the gripper's target is the sign
  of its action. Sent so, upstream's controllers take the same goals as an independent
  upstream kitchen given the deltas, to 1e-9, and the robot's joint positions agree to
  1e-7 (native suite). MuJoCo solves every contact together, so rounding reaches the
  rest of the kitchen as it does upstream's own: a change of 1e-14 in upstream's torso
  input moves a distractor settling in a cabinet by 4e-6 in one step.
- **Start.** Each episode starts at upstream's stowed posture with its 0.02 rad
  initialization noise and the torso at 0. Upstream settles every new kitchen with
  zero actions before the episode starts, and the controllers stay as that leaves
  them. Until its first goal the arm idles as upstream's does, on zero deltas, and
  the torso holds its starting lift.

Each `stop` ends the device's goal and holds the arm's measured flange pose (one never
commanded keeps idling) or the torso's measured lift, keeps the gripper's applied grip
target (keeping any grip), or commands zero base velocity.

## Handcrafted configuration

With `--config handcrafted` the arm and gripper take goals, the stepped, closed-loop counterparts of
uni-robot-agent's `move`, `grasp` and `release` tools. They are
`custom_interfaces/action/Json` actions: a goal, its feedback and its result are JSON objects, the backend
advances each goal inside its step (`kinex_sim.manipulation`), and the world only
carries them. A goal ends the other goals of its device, and a stop ends it. Nothing plans a path around
objects.

`arm/move` takes `{pose, profile, position_tolerance_m, orientation_tolerance_rad, max_steps}`: the pose of
`gripper/tcp` to reach, `[x, y, z, qx, qy, qz, qw]` in `arm/base`; a gear; tolerances that replace the
gear's, 0.001–0.1 m and 0.02–0.5 rad; and the most steps the goal takes, 1–60 and 60 by default.
`gripper/tcp` is robosuite's `gripper0_right_eef`, 0.097 m from the flange.

| `profile` | Most a 0.05 s waypoint lies from the TCP | Reached within |
|---|---|---|
| `standard` (default) | 4 cm | 0.03 m, 0.1 rad |
| `approach` | 4 cm | 0.02 m, 0.05 rad |
| `precision` | 1 cm | 0.005 m, 0.05 rad |

1. Each step commands a waypoint, a TCP pose at most the gear's step from the measured one, as
   RoboDojo's: the TCP turns toward the goal's orientation by at most the angle that sweeps the flange,
   0.097 m away, through half the step, and moves on the straight line by what the sweep leaves.
2. The waypoint's flange pose goes to upstream's `OSC_POSE`, as a flange pose target would (above).
   There is no IK: OSC tracks the waypoint at its own gains (kp 150, critically damped) and covers
   about a third of it in a step, so a move takes longer than RoboDojo's: in free space a standard 5 cm
   move arrives in 3–4 steps and a precision one in about 20. That is why a goal has 60 steps (3 s)
   here, not 24.
3. After each step the goal is judged by the measured TCP, never before the first. It succeeds once
   the TCP is within the tolerance of the pose (`reached`) or has taken `max_steps` steps (`max_steps`),
   and aborts when it gains too little over four steps (`stalled`: against an obstacle, or short of a
   pose the arm cannot reach) or moves away from the pose on two steps running (`diverging`).

The result is `{stop_reason, pose, position_error_m, orientation_error_rad, steps}` with the measured TCP
pose, and the feedback the errors and steps. Once a move ends the arm holds its last waypoint if it
succeeded, else its measured flange pose. An invalid goal ends at once as `invalid`, commanding nothing.

`gripper/grasp` (`{}`) commands the grip closed and keeps squeezing; `gripper/release` (`{opening}`, 0 to
1, fully open by default) commands the grip joint to `1 − 2 · opening`. Both judge the fingers' measured
opening, a fraction of their travel from 0 (touching) to 1 (at their stops); under a full command the
fingers settle about 1.2 mm short of each stop, so a closed grip reaches 0.03 and an open one 0.96. A
goal ends `reached` within 0.02 of its target, `stalled` when the fingers gain less than 0.005 over eight
steps (a grasp that stalls, as on an object, has succeeded), or `late` after 24 steps. The result is
`{stop_reason, opening, steps}`; the gripper keeps the goal's command once it ends.

## Perception library

In the handcrafted configuration the rig ships `kinex.lib.perception`
(`configurations/handcrafted/workspace/lib/perception.py`, `.kinex/lib/perception.py` in an exported workspace):

- `triangulate(views, frame)` is RoboDojo's ([RoboDojo](robodojo.md)): the pixels of one point in two
  or more views, each `(camera, [u, v])` or `(camera, [u, v], image or stamp)`, give the point where
  their rays meet. A camera's pose is its tf pose at the image's stamp, so the wrist camera serves from
  any arm pose. The point is valid when the rays are at least 1° apart, it lies in front of every
  camera, and it reprojects within 3 px of every pixel.
- `locate(camera, pixel, frame, depth=None, window_px=2)` locates a point from one RGB-D camera: pass
  the depth image `lib.images.camera_frame` returned with the image the pixel was read from (without
  it, the camera's current frame). The depth is the median of the valid samples within `window_px` of
  the pixel, and the point lies on the pixel's ray at that depth, from the camera's pose at the depth
  image's stamp. The result is `{valid, reasons, pixel, depth_m, samples, spread_m, point}`; `reasons`
  names `outside_image` or `no_depth`, and a large `spread_m` means the window straddles an edge.

## Basic configuration

Basic is the default: no `--config`, `--config default` and `--config basic` all select it. The arm and torso
take absolute joint targets, and the gripper grip targets, on topics, where the handcrafted configuration's arm and
gripper take goals:

```bash
kinex-sim setup robocasa/close-fridge --directory ../my-robocasa
kinex-sim launch robocasa/close-fridge --execution-mode stepped
```

- The arm's controller is robosuite's `JOINT_POSITION` in place of `OSC_POSE`, and
  `arm/joint_target` takes position-only `JointTrajectory` points for
  `robot0_joint1..7` (radians) in place of `arm/move`; there is no
  `arm/pose_state`.
- Both joint parts take absolute input once the kitchen has settled: they take native
  delta input during upstream's zero-action settling, so the posture holds. A target
  is the controller's goal at once, without upstream's 5 cm torso clip.
- The gripper's integrated command starts at the measured fingers' instead of 0.
- `gripper/target` (`std_msgs/msg/Float64`) takes the grip joint directly, and there are
  no `grasp` and `release` goals.
- A `stop` holds the arm's measured joint positions.
- The workspace ships no perception library.

The base and the RGB-D cameras are the same in both configurations. The [rig](../simulators/robocasa/rigs/robocasa-panda-omron/)
stores the standard profiles and URDFs. The [adapter configurations](../simulators/robocasa/robocasa_adapter/configurations/)
select the operations, motion controllers and client files. The [handcrafted configuration](../simulators/robocasa/robocasa_adapter/configurations/handcrafted/configuration.py)
binds the move and grip handlers. Its `profiles.yaml` contains the generated changes to the standard devices.

## v10 configuration

`--config v10` is the basic configuration's devices with a tool and skill library built on them in the workspace:
version V10 of a library distilled over RoboCasa's tasks on `--config basic`. Setup exports `kinex.lib.kitchen` as
`.kinex/lib/kitchen.py` and its seven skills as `.kinex/skills/<name>/SKILL.md` (`kitchen-playbook`,
`kitchen-perception`, `kitchen-navigation`, `kitchen-pick-place`, `kitchen-doors-drawers`, `kitchen-lids` and
`kitchen-controls`). The arm, torso and gripper take basic's targets, and the backend runs it as basic, so its
controllers and scoring are basic's:

```bash
kinex-sim setup robocasa/close-fridge --config v10 --directory ../my-robocasa-v10
kinex-sim launch robocasa/close-fridge --config v10 --execution-mode stepped
```

Its `kinex.lib.kitchen` is not the hexashell configuration's: it publishes basic's joint, grip and base velocity
targets and reads the cameras' depth itself, and the workspace ships no `kinex.lib.perception`. The adapter's
[`v10/workspace/`](../simulators/robocasa/robocasa_adapter/configurations/v10/workspace/)
holds the library and skills. The profile patch is empty.

## HexaShell configuration

The [device configuration](../simulators/robocasa/robocasa_adapter/configurations/hexashell/configuration.py)
binds the handlers in `arm.py`, `gripper.py`, `base.py` and `torso.py` to their action names.
The rig builder reads the same declarations for workspace operations.

`--config hexashell` serves the robot as [HexaShell](https://github.com/HexaFuture/HexaShell)'s RoboCasa tools
move it (its `hexashell/benches/arm.py` and `benches/robocasa/control.py`, Apache License 2.0): every actuator
takes its own goals, `custom_interfaces/action/Json` actions that the backend advances inside its step
([HexaShell controller](../simulators/robocasa/robocasa_adapter/configurations/hexashell/controller.py)), in place of basic's targets on topics and of the handcrafted configuration's `move`,
`grasp` and `release`. The controllers are upstream's composite controller as `create_env` loads it,
unchanged, as in the handcrafted configuration; the goals compute its inputs. The cameras are the standard RGB-D ones. The frames are the rig's own:
a pose is of `gripper/tcp` (robosuite's `gripper0_right_eef`, the grip site OSC tracks) in `arm/base`, and a
base pose is `[x, y, yaw]` in `base/odom`.

```bash
kinex-sim setup robocasa/close-fridge --config hexashell --directory ../my-robocasa-hexashell
kinex-sim launch robocasa/close-fridge --config hexashell --execution-mode stepped
```

A goal, its feedback and its result are JSON objects. The result's `stop_reason` says how it ended.
Only `reached` (a push's `angle`) succeeds. A device runs one goal at a time. When `arm/move` replaces
`arm/push` or vice versa, the previous goal stops sending feedback and returns a single `aborted` result
with `stop_reason` set to `ended`. A device's `stop` also ends the running goal. A malformed goal ends
immediately with `invalid` and sends no commands.
The world's wait ends when a goal ends.

| Operation | Goal | Ends as |
|---|---|---|
| `arm/move` | `{pose` or `poses`, `speed_m_s}`: the TCP through 1 to 512 poses on straight lines, rest to rest, at most 0.25 m/s and 60°/s | `reached` within 0.01 m and 3°; `blocked`; `short`; `strained`; `stretched` |
| `arm/push` | `{center, axis, angle_rad, direction, press_m, tilt_rad}`: push a hinged part the hand touches around its hinge, without holding it | `angle`; `no_touch`; `slid`; `stalled`; `cycles`; `strained`; `stretched` |
| `gripper/grasp` | `{}`: close and keep squeezing | `reached` once the fingers stop; `late` after 20 steps |
| `gripper/release` | `{opening}`: 0 to 1 in steps of 0.1 | as `grasp` |
| `base/drive` | `{pose}` straight to `[x, y, yaw]`, or `{about, turn_rad}` rigidly round a floor point, at most 0.4 m/s and 1 rad/s | `reached` within 0.01 m and 1°; `blocked`; `pushed`; `arm_strained`; `arm_stretched` |
| `torso/move` | `{height_m, speed_m_s}`: the lift to a height, at most 0.1 m/s | `reached` within 0.003 m at rest; `stalled`; `arm_strained`; `arm_stretched` |

- **Arm.** A move plans one trapezoidal profile along its poses, slower where the way leaves the elbow less
  than 50° short of straight. OSC lags a moving goal by 0.16 s, so each step's delta aims past the planned pose:
  feed-forward of the plan's velocity and acceleration, damping of the hand's velocity error and, at rest, a
  slow integral of what is left. A 10 cm move takes about 15 steps. Nothing checks a way for reach or for
  obstacles: the hand is `blocked` when it stays behind its plan without keeping up, and `short` when it comes to
  rest more than 0.01 m or 3° from its pose. Between goals the arm holds the pose it last reached in `arm/base`,
  in upstream's arm mode at every step, so the hand keeps its place in the moving arm base while the base drives
  or the lift moves.
- **Guards.** A goal or a hold gives way before the arm runs away. When a motor reaches 99 % of its torque
  limit with the elbow less than 90° short of straight (`strained`), the hand goes 5 cm toward the shoulder;
  when the elbow comes within 15° of straight (`stretched`), the arm goes back along its joints until it is 20°
  more bent. A drive or a lift during which the arm it carries gives way ends as `arm_strained` or
  `arm_stretched`. `arm/joint_state` carries the motors' torques as `effort` (N m; limits 80 for joints 1 to 5
  and 12 for 6 and 7).
- **Gripper.** Both goals wait for the measured fingers to stop and report the gap between them, `width_m`.
  `holding` says whether a close stopped on something (more than 0.004 m apart); after a grasp that holds, a
  release to an opening under the held width is a light hold. `gripper/grasped` (`std_msgs/msg/Bool`) repeats it
  and turns false once the gap has closed on nothing: what the fingers held slipped out.
- **Base.** A drive follows a trapezoidal path of the base's three joints with a term on the joint error, turned
  into upstream's base action by inverting its velocity controller with the joints' friction added back. It is
  `blocked` when the base stops moving short of its pose, and `pushed` when it is held 0.03 m or 3° off its path
  for 3 steps, as against a counter; `off_path` then says where it is relative to its plan.
- **Stops.** Each `stop` ends the device's goal: the arm then holds the measured pose, the lift its measured
  height, the gripper its commanded grip, and the base rests.

The workspace ships two function libraries, and no skills:

- `kinex.lib.kitchen` (`configurations/hexashell/workspace/lib/kitchen.py`) composes the goals: `move`, `move_by`, `arc`
  (a handle's way about its hinge, sent as poses), `push`, `home` (along the joints' straight line), `reachable`
  (the arm's IK along a straight line, before a move), `grasp` (with `light`), `release`, `drive_to`,
  `drive_by`, `turn_about`, `lift`, `rim_pick` (a round dish by the near side of its rim), `state`, and the
  conversions `in_arm`, `to_odom`, `from_odom` and `hand_rotation`. A motion returns its goal's result, also
  when the device aborted it.
- `kinex.lib.perception` (`lib/perception.py`), in place of the handcrafted configuration's, measures from depth alone,
  without a segmentation model:
  `locate` (a point at a pixel), `triangulate`, `project` (a point's pixel), `cloud` and `scene` (depth points,
  the robot's own left out by its links' frames), `surface_under`, `measure` (the object in a pixel box),
  `rim_of`, and `annotate` and `tile` (pictures with a pixel grid, marks, boxes, crop and zoom).

What HexaShell's tools did that this configuration does not: its `find` and its mask-based `measure` segment
images with SAM 3, and its robot mask is the simulator's segmentation render; neither is here. Its session kept
the things measured and the angles last asked for; a library function keeps nothing between calls, so a
program passes poses and measurements on itself.

## Episode timing and tasks

Each action interval advances 0.05 simulation seconds (25 MuJoCo substeps). The task,
seed and scene options (see [Scenes](#scenes-split-layout-and-style)) determine the
episode; building the kitchen takes about 10 s. A stepped run's step limit, the catalog's
`max_steps`, is upstream's dataset horizon for the task (for example 750 steps for
`PickPlaceCounterToCabinet`); the 48 tasks upstream gives no dataset take the longest of
those horizons, 7200 steps (360 s). A realtime run has none. `kinex-sim describe` states the kitchen the seed picked as its `initialization`. Success is the task's native predicate, scored
as upstream's evaluation scores it (`robocasa/wrappers/gym_wrapper.py`): evaluated again
after each step, once the kitchen has updated its fixtures' state, and that value is both
the success and the reward. As there, the predicate also runs inside the step, so tasks
that count calls in it (PreheatPot's heat timer, for example) count twice per step.
`--early-stop` ends the episode at its first success, and
RoboCasa has no failure termination.

The [task description](devices.md#task-description)'s `instruction` is the episode
metadata's language instruction (`get_ep_meta()["lang"]`), which depends on the kitchen and
objects the seed and scene options pick.

## Scenes: split, layout and style

A run selects its scene as upstream does, with launch flags for upstream's own arguments:

| Flag | Values | Default | Upstream argument | Selects |
|---|---|---|---|---|
| `--split` | `pretrain`, `target`, `all` | none | `create_env(split=...)` | the kitchens the seed picks from and the object instances (below) |
| `--layout-id` | 1–60 | the seed picks | `layout_ids` | the floor plan: walls, counters, cabinets and where each appliance stands (`kitchen_layouts/*/layoutNNN.yaml`) |
| `--style-id` | 1–60 | the seed picks | `style_ids` | the materials and appliance models: cabinet, counter, floor and wall textures, which sink, stove, fridge and so on (`kitchen_styles/*/styleNNN.yaml`) |

The split is upstream's `create_env` preset, passed to the kitchen unchanged:

| `--split` | Kitchens the seed picks from | Objects (`obj_instance_split`) |
|---|---|---|
| `target` | the 10 pairs `(i, i)`, i in 1–10 | `target`: per category, the held-out last instances (up to 5) |
| `pretrain` | layouts 11–60 × styles 11–60 (2,500) | `pretrain`: the instances before those |
| `all` | layouts 1–60 × styles 1–60 | every instance |
| none | as `all`, upstream's `create_env(split=None)` | every instance |

The seed then works exactly as upstream's: it seeds the kitchen's own generator, which picks
the kitchen from the split's, the fixtures' initial state, object categories and instances
within the split, their placements, the robot's base pose and the instruction.
`--split target --seed 3` builds the same episode as upstream's
`create_env(task, split="target", seed=3)`; Kinex-Sim also seeds Python's and NumPy's process
generators, which upstream leaves as they are. A layout or style id given overrides the
split's kitchens, as upstream's `collect_demos.py --layout/--style` does: an id not given
ranges over the split's group (1–10 for `target`, 11–60 for `pretrain`, 1–60 otherwise), and
the objects stay the split's. The seed picks only among the kitchens a task allows; an id the
task excludes fails to launch with an error naming the ids it excludes. Each episode record
states `split`, `layout_id` and `style_id`, the kitchen the seed picked or the ids pinned.

```bash
kinex-sim launch robocasa/close-fridge --split target --seed 2                         # a seed-picked target kitchen
kinex-sim launch robocasa/close-fridge --split target --layout-id 4 --style-id 4 --seed 2
```

### Training and evaluation splits

Upstream's datasets pair tasks with scenes: 300 pretraining tasks in the pretraining kitchens,
and 50 target tasks in 10 held-out kitchens with held-out objects. Kinex-Sim ships no datasets;
the split is the scene a run launches:

| | Pretraining (`pretrain300`) | Target (`TARGET_TASKS`) |
|---|---|---|
| Tasks | 300: 65 atomic and 235 composite | 50: 18 atomic-seen, 16 composite-seen, 16 composite-unseen |
| Flag | `--split pretrain` | `--split target` |
| Kitchens | layouts 11–60 × styles 11–60 (2,500) | the 10 pairs `(i, i)`, i in 1–10 |
| Objects | pretraining instances | held-out target instances |
| Human data | 100 demonstrations per task (`pretrain_human300`) | 500 demonstrations per task (`target50`) |

An evaluation's split is its benchmark's, not its tasks'. Upstream's multi-task learning
benchmark, which the [RoboCasa365 leaderboard](https://robocasa.ai/leaderboard.html) ranks,
evaluates the 50 target tasks in the pretraining kitchens (`--split pretrain`); its foundation
model learning benchmark evaluates them in the target kitchens (`--split target`). Both run 50
episodes per task and report the mean binary success; an episode succeeds at the first step its
predicate holds within the task's horizon, where `--early-stop` ends it. Upstream's reference
evaluation (`examples/robocasa/main.py` in robocasa-benchmark/openpi) builds one environment
with `seed=7` and resets it 50 times; launching 50 seeds draws from the same scenes, not that
sequence.

The 34 seen target tasks are also training tasks, and the 16 unseen ones are not. Layouts and
styles 1–10, and target objects, are the target scene: a training run should never use them.
All 350 tasks are in the catalog, which also holds 49 composite tasks in neither split. The
300 training tasks are upstream's registry, `PRETRAINING_TASKS["pretrain300"]`:

```bash
pixi run --frozen -e robocasa python -c "from robocasa.utils.dataset_registry import PRETRAINING_TASKS; print(*PRETRAINING_TASKS['pretrain300'], sep='\n')" | grep -v '^WARNING'
```

The 50 target tasks (`TARGET_TASKS`, native names, which also resolve as task IDs):

| Group | Tasks |
|---|---|
| Atomic, seen (18) | CloseBlenderLid, CloseFridge, CloseToasterOvenDoor, CoffeeSetupMug, NavigateKitchen, OpenCabinet, OpenDrawer, OpenStandMixerHead, PickPlaceCounterToCabinet, PickPlaceCounterToStove, PickPlaceDrawerToCounter, PickPlaceSinkToCounter, PickPlaceToasterToCounter, SlideDishwasherRack, TurnOffStove, TurnOnElectricKettle, TurnOnMicrowave, TurnOnSinkFaucet |
| Composite, seen (16) | DeliverStraw, GetToastedBread, KettleBoiling, LoadDishwasher, PackIdenticalLunches, PreSoakPan, PrepareCoffee, RinseSinkBasin, ScrubCuttingBoard, SearingMeat, SetUpCuttingStation, StackBowlsCabinet, SteamInMicrowave, StirVegetables, StoreLeftoversInBowl, WashLettuce |
| Composite, unseen (16) | ArrangeBreadBasket, ArrangeTea, BreadSelection, CategorizeCondiments, CuttingToolSelection, GarnishPancake, GatherTableware, HeatKebabSandwich, MakeIceLemonade, PanTransfer, PortionHotDogs, RecycleBottlesByType, SeparateFreezerRack, WaffleReheat, WashFruitColander, WeighIngredients |

Nine target tasks exclude some target kitchens, so with `--split target` the seed picks only
among the ones they allow, as upstream's does:

| Target task | Target kitchens `(i, i)` it builds |
|---|---|
| DeliverStraw, GetToastedBread, StoreLeftoversInBowl, ArrangeBreadBasket, GarnishPancake, PortionHotDogs | 2, 4, 7, 8, 9, 10 |
| RecycleBottlesByType | 2, 4, 7, 9, 10 |
| SeparateFreezerRack | 2, 7, 9 |
| WaffleReheat | all but 9 |

Likewise 116 training tasks exclude some training kitchens (RetrieveIceTray builds 450 of
the 2,500), and 30 of them exclude layout or style 11.

## Cameras, recording and demo

Observation cameras are 256×256 RGB-D in frames `<camera>/base` (vertical FOV 60° for the
agentview cameras and 75° for the wrist), with principal point `(width-1)/2, (height-1)/2`.
RGB is upstream's evaluation observation, with robosuite's antialiased rendering; depth,
which upstream's policies do not observe, comes from a separate single-sample renderer at
pixel centres, in millimetres along the optical axis, registered to the image. The near clip plane
scales with each kitchen's extent (about 2–3 cm). With `--record`, spectator views render
`robot0_agentview_left` and `robot0_eye_in_hand` into `third_person.mp4` and `wrist.mp4`.

```bash
kinex-sim demo robocasa --record ../ros_robocasa/demo
kinex-sim demo robocasa --config handcrafted
kinex-sim demo robocasa --config hexashell
kinex-sim demo robocasa/prepare-veggie-dip --execution-mode realtime --seed 2
kinex-sim launch robocasa/close-fridge --split target --layout-id 4 --style-id 4 --seed 0
```

The finite ROS-only demo moves the first arm joint by a joint target and the gripper by
grip targets (with `--config handcrafted`, the TCP 6 cm forward and back by `move` goals and the
fingers by `grasp` and `release`), lifts the torso, turns the base and
checks that it stops, and checks all three cameras.
With `--config hexashell` it moves the TCP 6 cm forward and back by `move` goals, closes and
opens the fingers by `grasp` and `release`, drives the base back from the counter and lifts
the torso, each by its goal.
It reports measurements as JSON and shuts down the graph.

Installed sources live in `.runtime/robocasa`, assets in `.runtime/assets/robocasa`,
and the ROS workspace in `.workspaces/robocasa`. The rig is rebuilt with
`pixi run --frozen -e robocasa python tools/robots/build_robocasa.py`.

## Checks

```bash
pixi run --frozen -e robocasa smoke      # representative tasks, every configuration's controls and rendering
pixi run --frozen -e robocasa test-ros
```

Native checks cover an atomic and a composite evaluation task and a task without a
dataset horizon, not all 365; that a split and seed build the same episode as upstream's
`create_env` for the target and pretraining splits; kitchen ids overriding a split;
invalid scene options and excluded kitchens; the handcrafted configuration's rollout beside an
independent upstream kitchen under its composite controller, in arm and base mode, its
flange pose tracking, and its move, grasp and release goals; the basic configuration's
joint controls and depth, and the standard devices and v10 running as basic; and the hexashell configuration's goals
(`test_robocasa_goals.py`): a move's line, speed and hold, malformed goals, a pose out of reach
giving way, a stop, a push that meets nothing, the fingers, the lift, drives to a pose, round a point and into a counter,
and the arm's torques. The graph tests launch every configuration, and `test_robocasa_kinex.py`
(with `KINEX_PYTHON`) commands the hexashell graph through `kinex.lib.kitchen` over Kinex's own
communication. `tests/kinex/unit/test_perception.py` checks the perception library, and
`tests/kinex/unit/test_kitchen.py` the hexashell configuration's two libraries with devices and
frames stood in. `tests/kinex/native/test_robocasa.py` (with `KINEX_PYTHON`)
compares the exported rig's FK through base, torso and arm, and the reported flange pose,
with MuJoCo.
