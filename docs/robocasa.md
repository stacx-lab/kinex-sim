# RoboCasa

RoboCasa runs in its own Python 3.12 / ROS Jazzy environment with the official
RoboCasa365 kitchens, tasks, success predicates and PandaOmron mobile manipulator: a
Franka Panda on a lift torso on an Omron holonomic base. The catalog holds all 365
tasks (65 atomic, 300 composite), including upstream's 300 training and 50 evaluation
tasks; a run's flags select the kitchen and objects (see
[Scenes](#scenes-split-layout-and-style)). By default the robot runs upstream's own composite
controller, with an operational-space arm. The arm and gripper take goals, as RoboDojo's do: the arm's
`move` steps the gripper's TCP to a pose, and the gripper's `grasp` and `release` run the fingers (see
[Goals](#goals)). The cameras are RGB-D, and the rig ships `kinex.lib.perception` (see
[Perception library](#perception-library)). `--config basic` gives the arm and torso absolute joint targets
and the gripper grip targets on topics, in place of goals (see [Basic configuration](#basic-configuration)):

```bash
kinex-sim prepare robocasa
kinex-sim tasks list --simulator robocasa
kinex-sim launch robocasa/pick-place-counter-to-cabinet --execution-mode stepped --record ../ros_robocasa/run
kinex-sim launch robocasa/pick-place-counter-to-cabinet --config basic --execution-mode stepped
```

`robocasa` selects `robocasa/pick-place-counter-to-cabinet`; task IDs are the
kebab-cased native class names, which also resolve as bare names. Upstream RoboCasa
is pinned to `456174f62b89b8fca99eaaf33949c29fec9cfc2a` and robosuite to
`5ce6643f3092639d08f7b0f90ed1c6a84f50552c` (1.5.2), exported into the same
generated tree. Three patches make object models load from a private temporary
file instead of writing into the shared asset cache, make counter placement
regions deterministic per seed, and accept GPU-UUID CUDA masks in robosuite's EGL
check. The environment pins NumPy 2.2.5 and MuJoCo 3.3.1, which RoboCasa asserts;
its learning and teleoperation extras (torch, LeRobot) are not installed.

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
| `arm` | joint | `arm/joint_state`, `arm/pose_state`, `arm/move` (action), `arm/stop`; with `--config basic`, `arm/joint_target` instead of `arm/move` and `arm/pose_state` |
| `gripper` | gripper | `gripper/joint_state`, `gripper/grasp` and `gripper/release` (actions), `gripper/stop`; with `--config basic`, `gripper/target` instead of the actions |
| `camera_left`, `camera_right`, `camera_wrist` | rgbd | `<camera>/{image,depth,camera_info}` |

The cameras are upstream's `robot0_agentview_left`, `robot0_agentview_right` (on
the torso lift) and `robot0_eye_in_hand`. The rig's frames chain the robot:
`torso` mounts on `base:base`, the arm on `torso:top` and the gripper and wrist
camera on `arm:flange`. The base is an unlocalized root; nothing relates it to
`world`.

## Base, torso, arm and gripper

All parts use upstream's controllers at its 20 Hz control rate. By default they are
upstream's composite controller as its `create_env` loads it (`default_pandaomron.json`),
unchanged: `OSC_POSE` for the arm and `JOINT_POSITION` on delta input for the torso,
with the native base and gripper commands. Each step the backend turns the arm's
flange pose (its goal's waypoint, or the pose it holds) and the torso's target into
the deltas that reach them, which upstream's controllers then take as a policy's.
`--config basic` gives both joint parts absolute targets instead
([Basic configuration](#basic-configuration)).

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
  ([Goals](#goals)). `arm/pose_state` reports the measured flange, and `arm/joint_state`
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
  carries the flag, so kinex-sim runs base mode exactly while the base's velocity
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

## Goals

The arm and gripper take goals, the stepped, closed-loop counterparts of uni-robot-agent's `move`,
`grasp` and `release` tools that RoboDojo's devices take ([RoboDojo](robodojo.md#goals)). They are
`custom_interfaces/action/Json` actions: a goal, its feedback and its result are JSON objects, the backend
advances each goal inside its step (`kinex_sim.core.goals`, shared with RoboDojo), and the world only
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

With its standard devices, not in the basic or library configurations, the rig ships
`kinex.lib.perception` (`lib/perception.py`, `.kinex/lib/perception.py` in an exported workspace):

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

`--config basic` gives the arm and torso absolute joint targets, and the gripper grip targets, on topics in
place of goals:

```bash
kinex-sim setup robocasa/close-fridge --config basic --directory ../my-robocasa-basic
kinex-sim launch robocasa/close-fridge --config basic --execution-mode stepped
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

The base and the RGB-D cameras are the same in both configurations.

## Library configurations

`--config v1` to `--config v10` are the basic configuration's devices with one version of a distilled tool and
skill library in the workspace: the library versions V1–V10 of an RSI H13 run over RoboCasa's 365 tasks, which
was itself run on `--config basic`. Setup exports the version's `kinex.lib.kitchen` as `.kinex/lib/kitchen.py`
and its skills (`kitchen-perception`, `kitchen-pick-place` and others) as `.kinex/skills/<name>/SKILL.md`; the
devices, controllers and scoring are basic's, and the backend runs a library configuration as basic:

```bash
kinex-sim setup robocasa/close-fridge --config v10 --directory ../my-robocasa-v10
kinex-sim launch robocasa/close-fridge --config v10 --execution-mode stepped
```

Each `catalog/robots/robocasa/robocasa-panda-omron/configurations/vN/` holds a copy of basic's `profiles.yaml`,
`lib/` and `skills/`. `tools/library_configurations.py robocasa SOURCE` writes them, and declares any new
version, from a directory of versions `V1/`, `V2/`, ... with `lib/*.py` and `skill/*/SKILL.md` each.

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
`create_env(task, split="target", seed=3)`; kinex-sim also seeds Python's and NumPy's process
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

Upstream's benchmark trains on 300 tasks in its training kitchens and evaluates on 50 tasks
in 10 held-out kitchens, with held-out objects. kinex-sim ships no datasets; the split is the
scene a run launches:

| | Train: pretraining (`pretrain300`) | Test: target (`TARGET_TASKS`) |
|---|---|---|
| Tasks | 300: 65 atomic and 235 composite | 50: 18 atomic-seen, 16 composite-seen, 16 composite-unseen |
| Flag | `--split pretrain` | `--split target` |
| Kitchens | layouts 11–60 × styles 11–60 (2,500) | the 10 pairs `(i, i)`, i in 1–10 |
| Objects | pretraining instances | held-out target instances |
| Human data | 100 demonstrations per task (`pretrain_human300`) | 500 demonstrations per task (`target50`) |

Upstream evaluates each task on 50 randomly sampled scenarios and reports the average binary
success; launching `--split target` with 50 seeds samples kitchens the same way, though the
seeds upstream's evaluation scripts use are not published. `--early-stop` ends each at its
first success.

The 34 seen test tasks are also training tasks, and the 16 unseen ones are not. Layouts and
styles 1–10, and target objects, are the test scene: a training run should never use them.
All 350 tasks are in the catalog, which also holds 49 composite tasks in neither split. The
300 training tasks are upstream's registry, `PRETRAINING_TASKS["pretrain300"]`:

```bash
pixi run --frozen -e robocasa python -c "from robocasa.utils.dataset_registry import PRETRAINING_TASKS; print(*PRETRAINING_TASKS['pretrain300'], sep='\n')" | grep -v '^WARNING'
```

The 50 test tasks (`TARGET_TASKS`, native names, which also resolve as task IDs):

| Group | Tasks |
|---|---|
| Atomic, seen (18) | CloseBlenderLid, CloseFridge, CloseToasterOvenDoor, CoffeeSetupMug, NavigateKitchen, OpenCabinet, OpenDrawer, OpenStandMixerHead, PickPlaceCounterToCabinet, PickPlaceCounterToStove, PickPlaceDrawerToCounter, PickPlaceSinkToCounter, PickPlaceToasterToCounter, SlideDishwasherRack, TurnOffStove, TurnOnElectricKettle, TurnOnMicrowave, TurnOnSinkFaucet |
| Composite, seen (16) | DeliverStraw, GetToastedBread, KettleBoiling, LoadDishwasher, PackIdenticalLunches, PreSoakPan, PrepareCoffee, RinseSinkBasin, ScrubCuttingBoard, SearingMeat, SetUpCuttingStation, StackBowlsCabinet, SteamInMicrowave, StirVegetables, StoreLeftoversInBowl, WashLettuce |
| Composite, unseen (16) | ArrangeBreadBasket, ArrangeTea, BreadSelection, CategorizeCondiments, CuttingToolSelection, GarnishPancake, GatherTableware, HeatKebabSandwich, MakeIceLemonade, PanTransfer, PortionHotDogs, RecycleBottlesByType, SeparateFreezerRack, WaffleReheat, WashFruitColander, WeighIngredients |

Nine test tasks exclude some test kitchens, so with `--split target` the seed picks only
among the ones they allow, as upstream's does:

| Test task | Test kitchens `(i, i)` it builds |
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
kinex-sim demo robocasa --config basic
kinex-sim demo robocasa/prepare-veggie-dip --execution-mode realtime --seed 2
kinex-sim launch robocasa/close-fridge --split target --layout-id 4 --style-id 4 --seed 0
```

The finite ROS-only demo moves the TCP 6 cm forward and back by `move` goals and closes
and opens the fingers by `grasp` and `release` (with `--config basic`, the first arm joint
by a joint target and the gripper by grip targets), lifts the torso, turns the base and
checks that it stops, and checks all three cameras.
It reports measurements as JSON and shuts down the graph.

Installed sources live in `.runtime/robocasa`, assets in `.runtime/assets/robocasa`,
and the ROS workspace in `.workspaces/robocasa`. The rig is rebuilt with
`pixi run --frozen -e robocasa python tools/robots/build_robocasa.py`.

## Checks

```bash
pixi run --frozen -e robocasa smoke      # representative tasks, both configurations' controls and rendering
pixi run --frozen -e robocasa test-ros
```

Native checks cover an atomic and a composite evaluation task and a task without a
dataset horizon, not all 365; that a split and seed build the same episode as upstream's
`create_env` for the target and pretraining splits; kitchen ids overriding a split;
invalid scene options and excluded kitchens; the default configuration's rollout beside an
independent upstream kitchen under its composite controller, in arm and base mode, its
flange pose tracking, and its move, grasp and release goals; and the basic configuration's
joint controls and depth. The graph tests launch both configurations.
`tests/kinex/unit/test_perception.py` checks the perception library. `tests/kinex/native/test_robocasa.py` (with `KINEX_PYTHON`)
compares the exported rig's FK through base, torso and arm, and the reported flange pose,
with MuJoCo.
