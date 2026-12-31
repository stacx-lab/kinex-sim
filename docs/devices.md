# Devices and robot catalog

Every device of a run is a set of endpoints on the single `world` node. They use
standard ROS types, `std_srvs/srv/Trigger` stops and three types of `custom_interfaces`
(`ros2/custom_interfaces`): `Now` and `Wait`, the world's services, and `Json`, the
free-form service of a lensed camera's geometry and the free-form action of a backend's goals. A ROS 2 program on the run's domain operates the
devices with nothing else: in the run's environment (`kinex-sim exec`), or anywhere
`custom_interfaces` is built. Each device is described by a profile of the
robot catalog (its endpoints, types, QoS, units, limits, frames and URDF), which
`kinex-sim setup` exports. The device types, operation names and profile format are
Kinex's, so a Kinex workspace uses an export as it is; see [Kinex](kinex.md).

A profile is what an agent reads, so it reads as any robot's would:

- A fact a field can state is in the field, not in a description: joints and their units
  (the URDF and `home`), grip range, limits, mounts, image and depth geometry, velocity axes.
- Nothing in it says a simulator serves the device: no execution mode, upstream name,
  renderer or evaluator. The world's operations are described alike in a stepped and a
  realtime run, in the words of Kinex's world device guide.
- Descriptions are exact and short: an operation's contract, and of a device only what its
  fields do not say.

What a simulator does behind a device belongs on its page here, not in the profile.

## Device contract

| Device type | Operations (endpoint, type) |
|---|---|
| `world` | `now` (`/world/now`, Now), `wait` (`/world/wait`, Wait), `stop` (`/world/stop`) |
| `joint` (arm, torso) | `joint_state` (`/<arm>/joint_state`, JointState), `joint_target` (`/<arm>/joint_target`, JointTrajectory), `stop` |
| `joint` commanded by its tip pose (HandsOn's arms, RoboLab's arm with `--config abs_ik`, LIBERO's arm with `--config osc`) | `joint_state`, `pose_target` (`/<arm>/pose_target`, MultiDOFJointTrajectory in `<arm>/base`), `pose_state` (`/<arm>/pose_state`, MultiDOFJointState), `stop` |
| `joint` commanded by its backend's action (RoboCasa's arm with `--config handcrafted`; RoboTwin's arms with `--config goal`, beside `joint_target`) | `joint_state`, `pose_state`, `move` (`/<arm>/move`, a Json action), `stop`; the action is the simulator's own ([RoboCasa's handcrafted configuration](robocasa.md#handcrafted-configuration)): a newer goal replaces the active one, and a stop ends it |
| `joint` that reports its tip (RoboDojo's arms) | `joint_state`, `joint_target`, `pose_state`, `stop` |
| `joint` that plans its own moves (RoboDojo's arms with `--config hexashell`) | `joint_state`, `pose_state`, `move` and `home` (Json actions), `plan` (`/<arm>/plan`, a Json service), `stop` ([HexaShell configuration](robodojo.md#hexashell-configuration)) |
| `joint` commanded by its backend's actions (RoboCasa's arm and torso with `--config hexashell`) | the arm: `joint_state` with effort, `pose_state`, `move` and `push` (Json actions), `stop`; the torso: `joint_state`, `move`, `stop` ([HexaShell configuration](robocasa.md#hexashell-configuration)) |
| `gripper` | `joint_state`, `target` (`/<gripper>/target`, Float64 position), `stop` |
| `gripper` commanded by its backend's actions (RoboCasa's gripper with `--config handcrafted`; RoboTwin's grippers with `--config goal`, beside `target`) | `joint_state`, `grasp` and `release` (Json actions), `stop` |
| `gripper` that says whether it holds something (RoboCasa's and RoboDojo's with `--config hexashell`) | `joint_state`, `grasped` (`/<gripper>/grasped`, Bool), `grasp` and `release` (Json actions), `stop` |
| `locomotion` (base) | `velocity` (`/<base>/velocity`, Twist), `odometry` (`/<base>/odometry`, Odometry), `stop` |
| `locomotion` driven by its backend's action (RoboCasa's base with `--config hexashell`) | `odometry`, `drive` (`/<base>/drive`, a Json action), `stop`; its drive mode accepts `drive`, and it takes no velocity |
| `rgb` (camera) | `image` (`/<camera>/image`), `camera_info`, in frame `<camera>/base` |
| `rgbd` (camera) | `image`, `depth` (`/<camera>/depth`, 16UC1 mm, same stamp as its image), `camera_info` |

LIBERO's [`visual` configuration](libero.md#visual-configuration) publishes the arm's `pose_state`
and accepts `move` goals of `gripper/tcp` in absolute arm-base coordinates. Only the gripper
declares `joint_state`; it takes `grasp` and `release` goals. All actuators retain `stop`.
Each RGB camera declares only `image`. The workspace keeps the rig's calibration and the
gripper's URDF; the arm has no URDF.

A gripper's `target` is the URDF position of its `grip` joint, in the simulator's
native command units. LIBERO's grip joint is `finger_joint1` in metres. ABC,
RoboTwin and RoboDojo keep their policies' normalized opening (0 closed, 1 open):
the gripper URDF has a geometry-less virtual drive joint `<side>_gripper` with
limits [0, 1], and the finger joints mimic it with the native affine scale
(`multiplier`, `offset`). Policies trained on the native action spaces therefore
command arms with absolute native joint positions and grippers with the same
normalized value they were trained on. RoboCasa's grip joint `gripper` is robosuite's
integrated command, limits [-1, 1] with `open: -1` and `closed: 1`, which its finger
joints mimic from their actuator ranges. BEHAVIOR's R1Pro grip joint `<side>_gripper`
is the evaluator's smooth command, limits [-1, 1] with `open: 1` and `closed: -1`.
RoboLab's `finger_joint` reports normalized closure from 0 to 1. A target above 0.5 closes the gripper.

HandsOn's Wuji hands are `joint` devices of 20 joints on their arm's `palm`, the tip link
of each ROKAE arm and the frame HandsOn's palm-pose actions command. BiDex-100's Sharpa hands are `joint` devices of 22 joints on their arm's
`flange`; as BiDex's evaluator does, Kinex-Sim passes their targets and the arms' to MuJoCo's
actuators unchanged, which bound them.

A base is a `locomotion` device in the single mode `drive`: `velocity`
declares the commandable axes in native units (RoboCasa and BEHAVIOR's R1Pro:
normalized `vx`, `vy`, `wz`), the base stops 0.5 s of world time after the last twist, and `odometry`
reports the twist in `<base>/base` with a pose in `<base>/odom` relative to the
episode start. Its `frames.base` is an unlocalized root; a mobile rig chains its
other devices from it (`torso` on `base:base`, the arm on `torso:top`).

World waits are sequential: one requested while another is pending is rejected, and
`world/stop` cancels the pending wait. `world/now` reports the world's time and the
episode budget, `used_s` and `max_s` in seconds of world time, the control steps taken
and the step limit times the control period (`max_s` inf without a limit). Only a
stepped run has a budget; a realtime run replies NaN for both. Realtime observes progress; stepped mode
advances only for a pending wait; shutdown interrupts it. Commands are
validated on the simulator owner thread; invalid ones are logged and keep the held
target. A device's `stop` holds the measured position, a gripper's keeps its applied grip
target so a held object stays gripped (Kinex's grip contract), a joint group a backend marks
`keep_target` (HandsOn's hands) keeps its applied joint targets for the same reason, and a
base's commands zero velocity; each stop is created after its command subscription, so a client that
discovered `stop` reaches the device.
Joint states and CameraInfo use transient-local reliable QoS. Images are reliable
and volatile and render only for subscribers: once per camera sample (30 Hz of
simulation time, or the simulator's own rate, 2 Hz for HandsOn), and at once for each
new subscriber, so a reader that subscribes, takes one frame and unsubscribes gets
the current frame even in a paused stepped world.

Camera profiles declare pinhole intrinsics in ROS pixel centers. A camera rendered
as an undistorted pinhole declares `distortion: {model: none}`; its FOV and rays
follow from the projection. A camera its evaluator renders through a lens
(HandsOn's head camera) declares the lens as OpenCV's Brown-Conrady model
(`opencv_brown_conrady`: k1, k2, p1, p2, k3) and its FOV, and the world node serves
three `custom_interfaces/srv/Json` services through that lens; images stay as rendered:

| Service | JSON request | JSON reply |
|---|---|---|
| `<camera>/geometry` | `{}` | `{streams: {color: descriptor}}`: width, height, projection, distortion, the optical `frame` and a `calibration_id` |
| `<camera>/unproject` | `{stream, calibration_id, pixels: [[u, v], ...]}` | `{rays: [[x, y, 1], ...]}` in the optical frame |
| `<camera>/project` | `{stream, calibration_id, points: [[X, Y, Z], ...]}`, Z > 0 | `{pixels: [[u, v], ...]}` |

The request is the `request` string and the reply the `response` string; a failure sets
`success` false and names its cause in `message`. A conversion names the `calibration_id`
that `geometry` returned, takes at most 8192 coordinates and returns null for an entry it
cannot convert. `camera_info` mirrors the profile, its plumb_bob D included, and is not a
geometry source. `fps` is null because frames
render on demand rather than at a fixed rate.

The world node publishes state and measurements without TF. Frames are data in the
profiles: a device's `frames` give its base, and a gripper's `tcp`, in a parent frame
written `device:frame`, and the URDF of a joint or gripper device (`model`) gives its
links from `joint_state`. A client composes them itself. The frame IDs on the graph name
these frames as `<device>/<frame>`: `<camera>/base` on images, `<base>/odom` and
`<base>/base` on odometry, `<arm>/base` for pose targets.

## Robot catalog and workspace setup

`kinex-sim robots list` discovers `simulators/<sim>/rigs/<rig>/workspace.yaml` and lists each
rig as `<sim>/<rig>`. A rig contains the measured frames, calibration and kinematic models.
The simulator's Python and ROS package is `<sim>_adapter`. Each device set lives under
`simulators/<sim>/<sim>_adapter/configurations/<name>/`.

Setup builds each export in order.

1. Resolve the task's robot ID and read fresh base profiles and URDFs from its rig.
2. Merge the selected configuration's optional `profiles.yaml`, a patch per device. The
   standard devices use `basic/`. Every simulator accepts `--config basic` and
   `--config default`. Other names require a manifest entry.
3. Pass the resulting profiles, native task and launch seed to the manifest's optional
   `workspace` hook. Merge its changes last. [HandsOn](handson.md#devices) adjusts camera
   geometry and removes commands for held limbs. [BiDex](bidex.md#episodes) moves cameras
   on out-of-domain episodes. The hook leaves the saved rig and other exports unchanged.
4. Set the domain and loaded flag, and copy the selected configuration's workspace files.
   Devices whose final profiles omit `model` export no URDF files.
   The resulting `.kinex/` contains regular files and works independently of this checkout.

Builders in `tools/robots` measure each
rig from its simulator (`build_abc.py`, `build_libero.py`, `build_robotwin.py`, `build_robodojo.py`,
`build_robocasa.py`, `build_behavior.py`, `build_handson.py`, `build_robolab.py`, `build_bidex.py`);
the native [Kinex checks](kinex.md#compatibility-checks) compare the exported profiles
with the simulator.

| Robot ID | Devices | Catalog tasks |
|---|---|---:|
| `abc/abc-yam` | `left_arm`, `right_arm` (YAM, `<side>_joint1..6`), normalized grippers, RGB-D `camera_top`, `camera_left`, `camera_right` | 33 |
| `robotwin/robotwin-aloha-agilex` | `left_arm` (`fl_joint1..6`), `right_arm` (`fr_joint1..6`; joint targets, and `<side>_gripper/tcp` move goals besides with `--config goal`), normalized grippers (grasp and release goals besides with `--config goal`), RGB-D `head_camera`, `left_camera`, `right_camera` | 50 Clean + 50 Hard |
| `robodojo/robodojo-arx-x5` | `left_arm`, `right_arm` (ARX X5, both `joint1..6`; joint targets, or `<side>_gripper/tcp` move goals with `--config hexashell`), normalized grippers (grasp and release goals with `--config hexashell`), RGB (RGB-D with `--config depth`) `head_camera`, `left_camera`, `right_camera` | 54 |
| `robocasa/robocasa-panda-omron` | `base` (Omron, locomotion), `torso` (lift), `arm` (Panda, `robot0_joint1..7`; joint targets, `gripper/tcp` move goals with `--config handcrafted`, or HexaShell's goals with `--config hexashell`), `gripper` taking its integrated command (grasp and release goals with `--config handcrafted`), RGB-D `camera_left`, `camera_right`, `camera_wrist` | 365 |
| `behavior/behavior-r1pro` | `base` (holonomic, locomotion), `torso` (`torso_joint1..4`), `left_arm`, `right_arm` (`<side>_arm_joint1..7`), smooth grippers, RGB-D `head_camera` (720²), `left_camera`, `right_camera` (480²) | 100 |
| `handson/handson-rokae-wuji` | `right_arm`, `left_arm` (ROKAE AR5, `joint1..7_<side>`, tip `palm`), `right_hand`, `left_hand` (Wuji, `<side>_finger1..5_joint1..4`), RGB `head_camera` (854×480), `left_camera`, `right_camera` (848×480, on the palms) | 66 |
| `robolab/robolab-droid` | `arm` (Panda, `panda_joint1..7`, flange poses with `--config abs_ik`), `gripper` (Robotiq 2F-85), RGB `left_camera`, `right_camera`, `wrist_camera` (1280×720) | 120 |
| `bidex/bidex-fr3v2-sharpa-tabletop`, `bidex/bidex-fr3v2-sharpa-dexjoco` | `right_arm`, `left_arm` (Franka FR3v2, `<side>_fr3v2_joint1..7`), `right_hand`, `left_hand` (Sharpa Wave, 22 joints), RGB-D `head_camera`, `left_camera`, `right_camera` (480×360, on the flanges); the two differ in the base pose | 152, 40 |
| `bidex/bidex-astribot-s1-sharpa` | `right_arm`, `left_arm` (Astribot S1, `astribot_arm_<side>_joint_1..7`), `right_hand`, `left_hand` (Sharpa Wave, 22 joints), RGB-D `head_camera` (in the head), `left_camera`, `right_camera` (480×360, on the flanges) | 20 |

The LIBERO rigs are the same Panda arm and gripper
with distinct fixed mounts and camera calibration. Each rig directory is a complete
workspace skeleton (`workspace.yaml` and `devices/<name>/profile.yaml`) whose
profiles carry its calibration. The shared URDFs and gripper, wrist-camera and world profiles
are relative symlinks into `simulators/libero/rigs/panda/`. The five rigs share one
[OSC profile patch](../simulators/libero/libero_adapter/configurations/osc/profiles.yaml)
generated by `tools/robots/build_libero.py`.

| Robot ID | Catalog tasks | Example task |
|---|---:|---|
| `libero/libero-panda-tabletop` | 20 | `libero/libero-spatial-01` |
| `libero/libero-panda-floor` | 10 | `libero/libero-object-01` |
| `libero/libero-panda-kitchen` | 50 | `libero/libero-10-03` |
| `libero/libero-panda-living-room` | 32 | `libero/libero-10-01` |
| `libero/libero-panda-study` | 18 | `libero/libero-10-06` |

```sh
kinex-sim robots list
kinex-sim tasks list --simulator libero --robot libero/libero-panda-tabletop
kinex-sim setup libero/libero-spatial-01 --directory ../my-libero-workspace --domain-id 83
kinex-sim launch libero/libero-spatial-01 --execution-mode stepped --domain-id 83
```

`kinex-sim setup` takes a task as `launch` does, with `--seed` and `--config`. It exports the
workspace that a launch of that task, seed and configuration serves: the task's rig in that
configuration, with the profile changes its simulator makes for that task and seed. HandsOn
changes its cameras' intrinsics and mounts by task and seed, and BiDex-100 moves cameras in its
`-ood` tasks (see their pages). The seed defaults as launch's does. Setup is offline: it exports
the profiles on the selected ROS domain into `.kinex/` (`workspace.yaml`, `devices/` and
`kinex.json`), every device loaded, so Kinex activates them all when it starts; it launches
nothing, and it refuses an existing workspace. Export a workspace
for each task, seed and configuration whose devices differ, and launch with the same ones.

A configuration can ship a function library (`kinex.lib.<module>`), saved programs and skills
in `workspace/lib/`, `workspace/programs/` and `workspace/skills/`. Setup refuses to overwrite
existing content. For example, [RoboDojo HexaShell](robodojo.md#configuration-layout) and
[RoboCasa handcrafted](robocasa.md#perception-library) each ship their own `lib/perception.py`, and RoboTwin's `goal` configuration ships
`lib/mover.py` ([Goal configuration](robotwin.md#goal-configuration)).

A simulator that serves alternative device sets declares each one in its manifest, as
`[configurations.NAME]` with a `description` and the device kinds it changes (`devices`).
RoboDojo's `depth` makes its cameras RGB-D. Its `hexashell` configuration gives the arms and grippers actions
([HexaShell configuration](robodojo.md#hexashell-configuration)); RoboCasa's `handcrafted` gives its arm and gripper goals
through upstream's own controllers, and its `hexashell` gives every actuator HexaShell's goals and ships two
function libraries ([HexaShell configuration](robocasa.md#hexashell-configuration)); RoboTwin's `goal` gives its arms
and grippers goals beside basic's `joint_target` and gripper `target` topics, an arm's move solving the pose once and
running the joints there ([Goal configuration](robotwin.md#goal-configuration)). They name their standard
devices `basic`, a configuration that changes nothing, so `--config basic` selects them as `--config default` and
no `--config` do.

The backend is created with `configuration=NAME`. The catalog tests export every rig in every
configuration its simulator declares and check the device kinds against the manifest.

## Episodes and judging

Task instructions and judging are not device operations or ROS topics. The agent's objective
is the episode's task description; the operator reads native outcomes with
`kinex-sim judge RUN_ID --json`.

### Task description

Every simulator describes an episode the same way: its native task and seed, the
instructions upstream's evaluator gives its policy for that episode, which may depend on the
seed or the scene, and under `episode` the episode the world initialized. When the episode
starts, the world node states it in the run log (`graph.log`) as one `task description: {...}`
line of JSON, and `kinex-sim describe` prints it for the live run on a ROS domain, the one launch
printed. It reads the line back, so it opens nothing and answers at once; `--json` prints the
JSON. Nothing is published on ROS or written to a file.

The instructions are the agent's: every key but `task`, `seed`, `episode` and `context`
(`kinex_sim.runtime.description.instructions`). A backend may state `context`, public scene
facts its instructions refer to, for a harness that words the task itself; RoboTwin states its
object descriptions there. The seed and `episode` are the operator's, for a harness to check
before it hands the agent its instructions:

| `episode` field | What it states |
|---|---|
| `execution_mode`, `period_s` | `stepped` or `realtime`, and the native control period |
| `max_steps` | The step limit: the catalog task's in a stepped run, `null` without one (realtime, or no upstream horizon) |
| `early_stop`, `configuration`, `scene` | The launch's options: early stop, device configuration and scene options |
| `initialization` | What the backend resolved from the task, seed and scene, such as RoboCasa's kitchen (`split`, `layout_id`, `style_id`), RoboDojo's `layout_id`, `layouts`, `layout_file`, `layout_sha256` and `native_eval_seed`, RoboTwin's and HandsOn's `native_seed`, RoboLab's `native_seed`, `run_index` and `scene`, BEHAVIOR's `instance`, LIBERO's `init_state_index` |
| `recording` | `null`, or its rate, size, views, and whether it is synchronous (`sync`, a stepped run's); every recording ends with the final state |
| `run`, `simulator`, `task_id`, `source_revision` | The run, the catalog task, and the simulator's pinned upstream revision |

```sh
kinex-sim launch robodojo/stack-bowls --execution-mode stepped --domain-id 83 --detach
kinex-sim describe --domain-id 83
```

```text
Task: stack_bowls
Seed: 0
Instruction: Stack the three bowls together.

Detailed instruction:
## Description
...
```

`instruction` is always there; a simulator whose evaluator gives its policy more text adds it
under its own name, such as RoboDojo's `detailed_instruction`. Each simulator's page says where
its instruction comes from: the backend states it as `description` once loaded.

A run is one episode; the world offers no reset, so starting over is the operator's:
stop the run and launch another. An episode ending at a step limit, a failed simulator
step or, with `--early-stop`, where the simulator's evaluator ends it (a success, or a
task failure with its cause) pauses physics, and wait replies from then on say that it has ended, never why.
The graph remains available for images and clock; new commands are rejected. The
episode's native outcome is appended once, when it ends or the run stops, to
`episode-results.jsonl` in Kinex-Sim's run directory; a simulator may add its own measures, such as BEHAVIOR's partial credit `q_score`
or RoboCasa's `split` and kitchen `layout_id` and `style_id`, except after a failed step. An interrupted run is marked stopped, not a successful terminal
episode. Judge records are separate from the agent workspace; this separation is not
an OS security sandbox.
