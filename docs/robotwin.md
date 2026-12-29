# RoboTwin

RoboTwin 2.0 runs its 50 evaluation tasks on the ALOHA AgileX dual-arm robot in
SAPIEN, with the clean-background `demo_clean` configuration (Clean) and upstream's
domain-randomized `demo_randomized` configuration (Hard). The integration
follows RoboEnv's RoboTwin device runtime. Upstream is pinned to
`ea8b21121ebb3cd201ff5b3fe361944ac94eda3f`; see the
[design and CLI guide](README.md) for shared lifecycle and timing contracts.
[RoboTwin 2.0-Plus](robotwin-plus.md) runs the same tasks under Plus's perturbation
configurations with this adapter.

```bash
kinex-sim prepare robotwin
kinex-sim tasks list --simulator robotwin
kinex-sim launch robotwin/handover-block-aloha-agilex --execution-mode stepped
kinex-sim setup robotwin/handover-block-aloha-agilex --directory ../my-robotwin-workspace
```

`robotwin` selects `handover_block`. Task IDs keep RoboEnv's embodiment suffix,
for example `robotwin/stack-blocks-two-aloha-agilex`; native names such as
`stack_blocks_two` also resolve, to Clean.

## Hard

Hard IDs add `-hard`, for example `robotwin/stack-blocks-two-aloha-agilex-hard`. A Hard
episode is the same task under upstream's `demo_randomized`: cluttered table, random
backgrounds, lighting and table height, and the `unseen` instruction pool
(`eval_instruction`). Its step limit is Clean's `step_lim` at the demonstrations' row period: upstream's evaluation
allows a policy `step_lim` actions, one demonstrated row of 0.06 s each, so a Hard episode has `step_lim` × 0.06 s of
world time, 1.5 × `step_lim` control steps of 0.04 s. Clean and Hard share native task names,
so the manifest's `task_selector = "catalog"` makes launches, preparation and checks
name the catalog task; the description and episode record still name the native task.

## Seeds

Seed k runs the scene upstream's evaluation runs as its episode k. Upstream
(`scripts/eval_policy_xpolicylab.py`) tries the native seeds 100000 and up in order,
and evaluates a seed only once its expert check passes:

- its scripted expert solves the scene (`plan_success` and `check_success`);
- the scene is stable;
- setup raises no error.

`simulators/robotwin/seeds.json` lists those seeds per task for Clean, and
`seeds-demo_randomized.json` for Hard, screened under its own configuration. The episode
record names the one in use as `native_seed`, and a seed past the table is refused.

`tools/robotwin_seeds.py` writes the table with upstream's own code:

- **Tree:** the pinned revision unpatched, with this checkout's assets.
- **Arguments and planner:** upstream's task arguments, and cuRobo v0.7.8, which
  aloha-agilex's configuration plans with.
- **Edits:** upstream's edits to mplib and SAPIEN (`scripts/_install.sh`).

cuRobo needs CUDA torch, so the screen runs in its own `robotwin-screen` environment;
the simulator's `robotwin` environment stays CPU-only.

Screen on idle GPUs, one task per GPU. cuRobo plans under a 10 s wall-clock budget, so
on a loaded GPU verdicts shift both ways: a screen at two tasks per busy GPU differed
from an idle one in 18 of the 50 tasks. Even on idle GPUs, a borderline
seed can flip between runs: about one seed in twenty to thirty in the hardest tasks
(`put_object_cabinet`, `scan_object`), as it would in upstream's own evaluation. The
table is one such run of upstream's check. The screen resumes an
interrupted run, and a larger `--count` extends the table:

```bash
pixi run --frozen -e robotwin-screen install-curobo   # once
pixi run --frozen -e robotwin-screen python tools/robotwin_seeds.py --gpus 0,1,2,4
# Hard: prepare a Hard task first, for the background textures
pixi run --frozen -e robotwin-screen python tools/robotwin_seeds.py --task-config demo_randomized --gpus 0,1,2,4
```

## Environment, source and assets

The `robotwin` Pixi environment is Python 3.12 with RoboEnv's pins (SAPIEN
3.0.0b1, mplib 0.2.1, toppra 0.6.9, CPU torch 2.4.1, NumPy 1.26.4); scipy 1.13.1
and open3d 0.19 replace releases without Python 3.12 wheels. cuRobo is not
installed: the expert dry run plans with mplib.

`patches/robotwin/0001-runtime.patch` is RoboEnv's runtime patch without its
unused YAM hunks: an explicit SAPIEN render device, optional cuRobo with mplib
planning, verified grasp candidates behind an embodiment flag, and planner effort
and seed from `ROBOENV_PLANNER_*`.

`patches/robotwin/0002-expert-plan-failures.patch` lets the expert dry run during load
continue past a failed plan: a grasp that finds no pose fails the plan instead of
raising, and later grasps return the placeholder actions of a replay without planning.
The run then reaches the episode info upstream's evaluation draws its instruction from;
its motion is discarded with the scene either way ([Timing and episodes](#timing-and-episodes)).

Preparation mounts the pinned `TianxingChen/RoboTwin2.0` packs
(`785feb15aa4a4f532395ad2b1d2be5f28cb561ad`): `embodiments.zip` and
`objects.zip`, each SHA-256 pinned. Hard tasks also mount the pinned
`background_texture.zip` (about 11 GB), so preparing all of `robotwin` includes it;
preparing Clean IDs alone does not.
With `KINEX_SIM_ASSET_SEED=DIR` naming a depot of the extracted packs, they
are verified against their archives (every member's size and CRC) and moved into
the store instead of being downloaded.

If an older checkout prepared RoboTwin before patch 0002, `kinex-sim prepare`
will report stale generated source. Stop active RoboTwin runs, move
`.runtime/robotwin` aside and rerun `kinex-sim prepare robotwin`. Keep
`.runtime/assets` in place to reuse the downloaded packs.

On a multi-GPU host, if the SAPIEN denoiser reports a CUDA memory access error,
expose one GPU per process and select its local CUDA index. For example, to run
on GPU 1, use

```bash
CUDA_VISIBLE_DEVICES=1 ROBOTWIN_RENDER_DEVICE=cuda:0 \
  kinex-sim demo robotwin/adjust-bottle-aloha-agilex-hard --config goal
```

## Devices

The ALOHA joint and grip target mapping, state and RGB-D operations are defined in the
[standard configuration](../simulators/robotwin/robotwin_adapter/configurations/basic/).
The [rig data](../simulators/robotwin/rigs/) supplies measured frames, profiles and URDFs for setup.

| Device | Interfaces |
|---|---|
| `world` | `world/now`, `world/wait`, `world/stop`, `/clock`, `world/spectator/*` while recording |
| `left_arm`, `right_arm` | `<arm>/joint_state`, `<arm>/joint_target`, `<arm>/stop`; `<arm>/pose_state` and `<arm>/move` besides with `--config goal` |
| `left_gripper`, `right_gripper` | `<gripper>/joint_state`, `<gripper>/target`, `<gripper>/stop`; `<gripper>/grasp` and `<gripper>/release` besides with `--config goal` |
| `head_camera`, `left_camera`, `right_camera` | `<camera>/image`, `<camera>/depth`, `<camera>/camera_info` |

Arm targets name the native joints `fl_joint1..6` (left) and `fr_joint1..6`
(right) in radians: the arm entries of upstream's 14-D `qpos` action. The native
URDF limits are ±10 rad placeholders. Gripper targets are upstream's normalized
gripper value from 0 (closed) to 1 (open); the finger drive target is
`gripper_scale` `-0.01 + 0.055 v` metres, so a closed command squeezes past the
finger stop. `joint_state` reports the same normalization of the measured finger,
which reads about 0.18 when the fingers touch. Each arm `stop` holds the measured
position; a gripper `stop` keeps its applied grip target, so a held object stays squeezed.
Targets on topics command the devices by default, the [basic configuration](#basic-configuration);
`--config goal` gives them goals besides ([Goal configuration](#goal-configuration)).

Cameras are D435 models at 320×240 (fx = fy ≈ 358.64 px, principal point at the
image center). RGB is upstream's ray-traced render; registered depth comes from a
raster twin of each camera at pixel centers, as in RoboEnv, with the same stamp as
its image. The rig `robotwin/robotwin-aloha-agilex` holds
the arm chains from `arx5_description_isaac.urdf`, the measured mounts, the TCP
(upstream's tcp pose, 0.12 m ahead of each wrist flange) and the camera mounts.

The flange is `fl_link6` (left) and `fr_link6` (right), upstream's `move_group`, the link its
planners solve. In the goal configuration `pose_state` reports its measured pose in
`<arm>/base`, and move goals control the TCP, `<gripper>/tcp`.

### Basic configuration

Basic is the default: no `--config`, `--config default` and `--config basic` all select it. It commands the
devices on topics: each arm takes `<arm>/joint_target` and each gripper `<gripper>/target`, and no device
serves a goal. The rig's device profiles are basic's: the adapter's `configurations/basic/` changes none of them,
and it ships no library.

### Goal configuration

With `--config goal` each arm and gripper takes goals beside basic's targets: an arm's `move` solves the pose of
its gripper's TCP once for the arm's joints and runs the joints there in joint space, as a program's joint
trajectory would ([mover.py](../simulators/robotwin/robotwin_adapter/configurations/goal/mover.py)),
and a gripper's `grasp` and `release` run its fingers until they stop. The goals are `custom_interfaces/action/Json`
actions of this backend's own: a goal, its feedback and its result are JSON objects, the
[configuration's executor](../simulators/robotwin/robotwin_adapter/configurations/goal/configuration.py) advances
each goal inside the step, and the world only carries them (see [Actions](adding-a-simulator.md#actions)). The
adapter's `configurations/goal/` holds these profile changes and the workspace library `kinex.lib.mover`
(`workspace/lib/mover.py`); the cameras stay RGB-D.

Each device takes its latest command. An accepted `<side>_arm/joint_target` trajectory or `<side>_gripper/target`
opening ends that device's active goal. A goal that commands a device takes over its target and cancels any
remaining trajectory points. A newer goal of the device, or its stop, ends the active one. Other devices keep their
commands.

```bash
kinex-sim setup robotwin/stack-blocks-two-aloha-agilex --config goal --directory ../my-robotwin-goal
kinex-sim launch robotwin/stack-blocks-two-aloha-agilex --config goal --execution-mode stepped
```

`<arm>/move` takes `{pose, arrive, contact}`: the pose of `<gripper>/tcp`, `[x, y, z, qx, qy, qz, qw]` in
`<arm>/base`; whether the arm settles on it (`true`, the default) or only passes through; and whether the move is
meant to meet an object or the table (`contact`, `false` by default), as a gripper's final approach or a press.

1. The flange of the pose is solved on the kinematic model of upstream's planner (`robot.<side>_mplib_planner`)
   by the IK search of Kinex's `kinex.common.kinematics`: Levenberg-Marquardt whose
   damping adapts to each step, five attempts from a start and from starts perturbed by up to 0.35 rad, the
   solution nearest the start; bounded by 200 steps an attempt rather than Kinex's 0.1 s, so that a solve does not
   depend on load. It solves three ways in turn: the exact pose; the hand's approach axis, the TCP's x, aligned with
   the pose's and the roll about it free (`free roll`, Kinex's `free_axis`); the TCP's position alone
   (`position`). Each way starts from the measured joints and, when that gives no usual posture, from the usual
   posture and from home. A solution must put the TCP within 1.5 cm of the pose's position. The first way that
   gives a usual solution wins, its solution nearest the measured joints; with no usual solution, the first one
   found. The goal ends `unreachable` as it starts, moving nothing, when no way solves.
2. Usual: the arm URDFs' limits are placeholders (±10 rad), so a solution can fold the elbow the other way. A
   solution is usual when no joint lies more than 0.15 rad outside the joint ranges of upstream's RoboTwin 2.0
   Clean expert demonstrations (`mover.USUAL`, that dataset's joint-state statistics), on joints whose range
   spans less than a turn; their mean is the usual posture. Each joint of a
   solution is taken a whole turn nearest the measured one.
3. The joints run to the solution together on a rest-to-rest quintic (Kinex's `lib.motion.trajectory` profile),
   one point per 0.04 s step, as fast as the joint that travels farthest allows within 3 rad/s and 3 rad/s², the
   acceleration bound of upstream's expert planner for this embodiment (cuRobo's `max_acceleration`): a 1 rad
   reach lasts 1.39 s. The move sends each point as an immediate position target with zero target velocity.
   Nothing ends the path early, contact included, and nothing checks it for collisions.
4. After the last point the arm settles, checked then and every second step, at most 5 times: until its joints are
   within 0.005 rad of the solution (0.03 rad with `arrive` false) or the largest joint error decreases by less
   than 0.002 rad. If progress stalls or the settling time runs out with a joint still outside the pass-through
   tolerance, the goal ends `blocked`: it aborts and the arm holds its measured joints, unless the goal declared
   `contact`; then it succeeds and the arm holds the solution. Otherwise it succeeds as `done`.

The result gives `stop_reason` (`done`, `blocked`, `unreachable`, `ended`, `invalid`), the measured TCP `pose`,
`position_error_m`, `orientation_error_rad`, `ik` (`exact`, `free roll` or `position`) and `steps`. Once it ends the
arm holds the solution on success, a blocked contact move included, and its measured joints when it aborted or was
ended. A goal the backend cannot read ends `invalid` as it starts and commands nothing. The measured TCP errors are
diagnostics.

`<gripper>/grasp` takes `{}` and closes: it commands the closed value, which lies past the finger stop to squeeze,
and keeps it. `<gripper>/release` takes `{opening}`, a grip joint position, fully open by default. A goal ends once
the opening is within 0.02 of its target (`reached`: for a grasp, nothing is between the fingers, which stop at
0.182), once the fingers gain less than 0.005 on it over eight frames (`stalled`: for a grasp, they have stopped on
an object), or after 30 frames (`late`). A grasp succeeds reached or stalled, a release only reached. The result
gives `stop_reason`, the measured `opening` and `steps`, and the gripper keeps its goal's command. The empty fingers
close in 9 frames and open fully again in 23.

Sending a goal advances no time. Send both arms their goals, then wait on the world: a wait ends on the frame a goal
ends and names it, so waiting for goals costs no more budget than their motion (see the shared
[wait semantics](README.md)).

`kinex.lib.mover.move(poses)` runs 1 to 8 entries in order, each a pose of either
arm in `world:base` (or nothing) and either gripper's opening. The arms of an entry get their goals together; they
settle where a gripper acts (with them, or alone in the next entry) and at the call's last pose, and pass the
others. A close is the gripper's `grasp`, a wider opening its `release`. It returns a report: the status
(`done`, or the pose that stopped short and why), each entry's poses with how far each arm ended from its pose and
how it solved it, the measured TCPs in `world:base`, each gripper's command, measured opening and whether it holds
something, the world time and what is left of the episode's budget. It never raises for a motion that stopped short.

## Timing and episodes

Physics runs at 250 Hz. Each 0.04 s control frame spans ten physics substeps.
Both `basic` and `goal` track timed `<arm>/joint_target` trajectories with velocity
feedforward. The adapter samples the commanded positions at the start and end
of the frame, then linearly interpolates between them over the ten substeps.
Each substep uses the frame's mean target velocity, which reduces the lag from
joint damping. Clients supply positions and `time_from_start` as usual.

Immediate targets, stops, held positions and the points from an arm's `move`
goal use zero target velocity. The native normalized `set_gripper` runs before
every substep, keeping its saturation and per-call rate limit. The control
period stays fixed even though upstream's own `take_action` retimes each
action with TOPP over a variable number of substeps.

The episode starts as upstream evaluation does: `setup_demo` for the native seed in
evaluation mode, the expert dry run (`play_once`), then `setup_demo` again. Evaluation
mode (`eval_mode`) selects the background texture pool, whose size shifts every later
draw of the seed, so only under it does the dry run see the scene that is evaluated.
The dry run plans with mplib, not the seed screen's cuRobo, so its plan may fail on a
screened seed; it then runs on to its episode info (patch 0002), and an episode whose
info yields no instruction refuses to start, where upstream would fall back to the task
name. Loading takes about a minute. Success is
upstream's `check_success`, evaluated on every substep from the first action on, as
upstream's `take_action` does, and latched. A stepped
episode's step limit is the catalog's `max_steps`, the native `step_lim` for Clean and 1.5 times it for
[Hard](#hard); a realtime run has none. `--early-stop` ends the
episode at the first success, as the evaluator does; RoboTwin has no failure termination.

The [task description](devices.md#task-description)'s `instruction` is the one upstream's
evaluation then gives its policy (`build_instruction`): drawn for the native seed from the dry
run's episode details, among the task config's `eval_instruction` pool (`seen` for `demo_clean`,
`unseen` for Hard's `demo_randomized`), as for upstream's default 100-episode evaluation. Its `context` names, from upstream's object
descriptions, the objects that scan_object, put_object_cabinet, place_object_basket,
place_object_scale, place_object_stand and place_a2b_left/right act on (each raw name and its
last `seen` description) and adjust_bottle's assigned arm; other tasks state `{}`.

### Changes on the way

RoboTwin's scenes stand still. `--event KIND`, an option of Kinex-Sim's own, lets one thing change while the arms are
at work, at most once per episode, in the scenes that `simulators/robotwin/events-demo_randomized.json` lists (Hard only):

| Kind | What changes | When |
|---|---|---|
| `target` | the object to be taken is knocked aside by 6–8 cm and up to 30° | an open hand has moved 5 cm and comes within 10 cm of it |
| `bystander` | the same happens to an unrelated object | the same, while both hands are at least 10 cm from it |
| `destination` | the thing that the object is to be put on is knocked aside | the held object has half of its way there left |
| `dropped` | the held object is back on the table below | the same |
| `occupied` | an unrelated object stands at the destination | the held object has covered a tenth of its way there |

`robotwin_adapter/events.py` decides from the simulator's own poses, alike for whoever moves the arms, and waits while
something is in the way of the new place. `destination` comes before halfway, but not in the first tenth of the way, when the
hand or what it holds gets within 3 cm of the new place. A scene's change is the same every time.

Upstream's check takes a passing moment for success, which a falling object can bring about. An episode with an event
succeeds when a finger has touched the object since the change and the check holds while the object has stood still for
0.4 s and no finger is on it; with `occupied` the object may also stand upright on the bare table 10–25 cm from the
destination, and nothing counts while the thing at the destination is pushed over or more than 3 cm away. The step limit
is 30 s of world time longer. With `--early-stop` an episode whose task is done before the change comes ends as a failure
with the cause `done before the event came`. The outcome record adds `native_success`, upstream's verdict, and `event`:
what changed and when, why nothing did, how long after the change the task was solved, and the step at which it would have
been solved had pushing been allowed (`placed_after_pushing_step`).

The table's scenes were chosen once, without a policy, among Hard's screened scenes in which one hand takes the last
object and puts it down. With the change made at the start, the key poses of upstream's scripted expert, moved along with
the objects, solve each scene by the verdict above (for `occupied`, beside the destination), and a change while the object
is carried also comes by itself on the expert's own way. The table has up to 50 scenes of a kind, taken in turn from the
tasks: 123 scenes of 23 tasks.

## Recording and checks

With `--record`, spectators `third_person`, `left_wrist` and `right_wrist` follow
the head and wrist cameras at 960×720.

```bash
pixi run --frozen -e robotwin smoke                      # native: timing, gripper, episode, rendering
KINEX_SIM_ALL_TASKS=1 pixi run --frozen -e robotwin smoke # all 50 Clean and 50 Hard tasks load and step
pixi run --frozen -e robotwin test-ros
kinex-sim demo robotwin
kinex-sim demo robotwin --config goal
```

For the goal configuration, `simulators/robotwin/tests/unit/test_robotwin_mover.py` checks the goals without
SAPIEN (the solve's choice, the joint path, settling and results) and how the backend starts, steps and ends them,
and `test_robotwin_catalog.py` their profiles, numbers and library against the rig builder. The native tests check
the TCP against SAPIEN, the move's IK on upstream's planner model, a move, and a grasp and release; the graph test a
move, a grasp and a release, an unreachable pose, and a joint target that ends a move.

`simulators/robotwin/tests/unit/test_robotwin_events.py` checks the [changes on the way](#changes-on-the-way) without
SAPIEN: when each comes, where it puts things and what counts as solved after it. A native test has a hand come to a
`target`.

`tests/kinex/native/test_robotwin.py` (with `KINEX_PYTHON`) checks the exported rig's arm FK,
finger links, TCP and camera mounts against SAPIEN.
