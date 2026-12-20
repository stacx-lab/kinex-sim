# RoboDojo

RoboDojo runs its 42 simulation tasks, and the twelve `*_random` variants of its
generalization tasks, on the dual ARX X5 rig in Isaac Sim 5.1, with upstream's saved
evaluation layouts. The integration follows RoboEnv's
RoboDojo device runtime. Upstream is pinned to
`1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e` (RoboDojo Verified, its `main` of 13 December 2026), with its Isaac Lab fork
(`yuechen0614/IsaacLab@afca7b09`) and cuRobo fork (`yuechen0614/curobo@895c6517`)
pinned as nested sources: each fork's `main`, which upstream's `scripts/install.sh` installs
(`git submodule update --remote`), rather than the tree's cuRobo gitlink (`d17b54ce`). See the
[design and CLI guide](README.md) for shared lifecycle and timing contracts.

```bash
kinex-sim prepare robodojo
kinex-sim tasks list --simulator robodojo
kinex-sim launch robodojo/stack-bowls --execution-mode stepped --timeout 1800
kinex-sim setup robodojo/stack-bowls --directory ../my-robodojo-workspace
kinex-sim setup robodojo/stack-bowls --config depth --directory ../my-robodojo-depth-workspace
kinex-sim launch robodojo/stack-bowls --config depth --execution-mode stepped --timeout 1800
kinex-sim launch robodojo/stack-bowls --config hexashell --execution-mode stepped --timeout 1800
```

`robodojo` selects `pack_objects_into_box`. Each `*_random` variant
(`robodojo/make-toast-random`) is upstream's own task with its own saved layouts and the base
task's step limit. Three competition tasks (`imitate_sorting_sequence`, `make_kong`,
`play_tic_tac_toe`) add a Franka support arm that the native environment drives;
it is not a device.

## Native worker

Isaac Sim 5.1 publishes Python 3.11 wheels only, while ROS Jazzy from RoboStack is
Python 3.12. The world node therefore runs in the `robodojo` environment (the
shared ROS environment) and proxies `robodojo_adapter.backend.RoboDojoSim`,
which runs on the main thread of a worker process in `robodojo-native` (Python
3.11, Isaac Sim 5.1, CUDA 12.8 torch 2.7, RoboEnv's pins). Calls are sequential
over a private socket, so the ROS clock, waits and device semantics are the same
as for in-process simulators; a dead worker stops the graph. The worker sees
only one GPU, the first in `CUDA_VISIBLE_DEVICES` (default 0), and renders on its
Vulkan device: on IOMMU hosts Kit otherwise validates peer-to-peer access between
every GPU, holding each for minutes. It imports torch before Kit starts, since
torch's bundled OpenMP needs static TLS that Kit's plugins would otherwise use up.
See [Isaac Sim 5.1 startup](README.md#isaac-sim-51-startup) for the optional RTX workaround on the L40S host.
`robodojo-native` carries its own FFmpeg, because upstream's EvalEnv streams every episode's
camera frames to an ffmpeg process (libx264) from the worker: without one, every episode
would end in an error at its end. The worker runs from the generated tree, `.runtime/robodojo`, as
upstream's scripts run its evaluation from its root, so EvalEnv's own run records under `eval_result/`
(its stream files, and a resume manifest when a layout fails the settle check) stay there.

Isaac starts, compiles shaders and builds the scene before the episode starts: allow
several minutes (the default launch timeout is 900 s; the first launch on a host
may need `--timeout 1800`). A worker serves the one task it was launched with.

## Source and assets

Preparation exports RoboDojo with both forks into `.runtime/robodojo`, applies
two of RoboEnv's patches (success and a failed constraint end an episode only with early stop; an
injected model client replaces the policy server), and installs the forks as editable packages into
`robodojo-native`. Two more of RoboEnv's are not applied: its predicate diagnostics hooks, which nothing
reads, and Isaac Lab's livestream requirement as an extra, which an install without dependencies never
resolves. A third patch lets upstream's cuRobo planner read its
`curobo_tmp.yml` template, with `${ASSETS_PATH}` replaced. Upstream's install script writes that
same file as `curobo.yml` (`utils/update_embodiment_config_path.py`), but Kinex-Sim never writes
into the pinned asset store.

Assets come from the `RoboDojo-Benchmark/RoboDojo` dataset at
`7289160159f99f9a65d3dc56921b053e14676326`, the commit upstream's README names
(`Assets/ASSET_VERSION.json` 2026.12.01): 15,018 files
(41 GB) under `Assets/`, each pinned by LFS SHA-256 or git blob SHA-1 in the dataset listing.
With `KINEX_SIM_ASSET_SEED=DIR`, a depot laid out as `DIR/robodojo/<revision>/Assets` is
verified file by file and moved into the store; otherwise files are downloaded
once at a polite request rate. A seed of hard links to an earlier revision's files, with the
changed files replaced, bumps the pin without copying.

## Devices

For the reduced interface with relative `<side>_gripper/tcp` moves and grasp and release actions, see
[Visual configuration](#visual-configuration).

| Device | Interfaces |
|---|---|
| `world` | `world/now`, `world/wait`, `world/stop`, `/clock`, `world/spectator/*` while recording |
| `left_arm`, `right_arm` | `<arm>/joint_state`, `<arm>/pose_state`, `<arm>/joint_target`, `<arm>/stop`; `<arm>/move`, `<arm>/home` and `<arm>/plan` in place of `<arm>/joint_target` with `--config hexashell` |
| `left_gripper`, `right_gripper` | `<gripper>/joint_state`, `<gripper>/target`, `<gripper>/stop`; `<gripper>/grasp`, `<gripper>/release` and `<gripper>/grasped` in place of `<gripper>/target` with `--config hexashell` |
| `head_camera`, `left_camera`, `right_camera` | `<camera>/image`, `<camera>/camera_info`; `<camera>/depth` with `--config depth` |

Both arms keep upstream's joint names `joint1..joint6` (radians; native limits
±10 rad for joints 1–5 and ±3.14 for joint 6); the device disambiguates them.
Targets on topics command the devices by default, the [basic configuration](#basic-configuration): upstream's
`<side>_arm_joint_state` action entries and its normalized `<side>_ee_joint_state`
value. `--config hexashell` selects [HexaShell actions](#hexashell-configuration). A gripper's position runs from 0 (closed) to 1 (open), mapped by `gripper_scale`
to finger targets `-0.01 + 0.054 v` metres; `joint_state` reports the same
normalization of the measured primary finger (about 0.185 when the fingers touch).
Each arm `stop` holds the measured position; a gripper `stop` keeps its commanded
grip, so a held object stays squeezed.

Cameras are RGB, as upstream's evaluation renders them, or RGB-D in the depth
configuration below. They are the head camera (Gemini 345Lg model, fx ≈ 288.13 px) and
two D435 wrist cameras (fx ≈ 397.04 px), all 640×480,
rendered through RoboDojo's tiled render products. Isaac's symmetric frustum puts
the principal point at the image center, (319.5, 239.5) in ROS pixel coordinates.
The rig `robodojo/robodojo-arx-x5` holds the X5 chains from `X5A.urdf`, mounts
at (∓0.3, −0.45, 0.765) with upstream's yaw of 90.017°, RoboEnv's TCP (the pad center, 0.15 m
ahead of `link6`) and the measured camera mounts. The yaw is the one upstream's rounded root quaternion,
`[0.707, 0, 0, 0.707]`, gets in Isaac, which completes it to unit length by its last component; the
mounts are measured from the simulation, so the rig has it too.

The flange is `link6`, upstream's `ee_link` and cuRobo's tool frame. `pose_state` reports its
measured pose in `<arm>/base`. HexaShell moves the gripper's TCP, `<gripper>/tcp`.

## Configuration layout

The [manifest](../simulators/robodojo/simulator.toml) lists the five choices for `--config`.
The Python and ROS package is `robodojo_adapter`. After updating an existing checkout, run
`kinex-sim prepare robodojo --task pack_objects_into_box` to rebuild the ROS workspace.

| Configuration | Device composition | Workspace content |
|---|---|---|
| [basic](../simulators/robodojo/robodojo_adapter/configurations/basic/configuration.py) (default) | Joint and grip target topics, RGB cameras | None |
| [depth](../simulators/robodojo/robodojo_adapter/configurations/depth/configuration.py) | Standard arms and grippers, RGB-D cameras | None |
| [hexashell](../simulators/robodojo/robodojo_adapter/configurations/hexashell/configuration.py) | Arm and gripper actions, a planning service, grasp state, RGB cameras | [Two libraries](../simulators/robodojo/robodojo_adapter/configurations/hexashell/workspace/lib/) |
| [visual](../simulators/robodojo/robodojo_adapter/configurations/visual/configuration.py) | Relative moves, HexaShell gripper actions and three calibrated RGB views | None |
| [v10](../simulators/robodojo/robodojo_adapter/configurations/v10/configuration.py) | Standard devices | [Tools and skills](../simulators/robodojo/robodojo_adapter/configurations/v10/workspace/) |

The [backend](../simulators/robodojo/robodojo_adapter/backend.py) binds the selected operations to the
[native environment](../simulators/robodojo/robodojo_adapter/native/environment.py), which owns Isaac,
sensors, actuators and scoring. The [rig builder](../tools/robots/build_robodojo.py) reads the same device
declarations and combines them with measured geometry. The [rig](../simulators/robodojo/rigs/robodojo-arx-x5/)
stores measured profiles and URDFs. Each adapter configuration holds its generated `profiles.yaml`
and any client files in `workspace/`. Offline `setup` copies the selected files into the Kinex workspace.
Its libraries run on the client.

For HexaShell, edit [arm.py](../simulators/robodojo/robodojo_adapter/configurations/hexashell/arm.py)
for `move`, `home` and the `plan` binding, and
[gripper.py](../simulators/robodojo/robodojo_adapter/configurations/hexashell/gripper.py)
for `grasp`, `release` and `grasped`. One [controller](../simulators/robodojo/robodojo_adapter/configurations/hexashell/controller.py)
per episode coordinates both sides. The common ROS runtime provides state, target and stop endpoints.

### Basic configuration

Basic is the default: no `--config`, `--config default` and `--config basic` all select it. It commands the
devices on topics, with upstream's own action entries: each arm takes `<arm>/joint_target` and each gripper
`<gripper>/target`, and no device serves a goal. The rig's device profiles are basic's, so its
`configurations/basic/profiles.yaml` changes none of them, and it ships no library.

### Visual configuration

Use `--config visual` for a loop of short actions and fresh observations. In stepped mode,
the world stays still while the agent examines the images and decides what to do next.

```bash
kinex-sim setup robodojo/pack-objects-into-box --config visual --directory ../workspace_robodojo_visual --domain-id 84
kinex-sim launch robodojo/pack-objects-into-box --config visual --execution-mode stepped --domain-id 84
```

The workspace contains the profiles and the grippers' URDFs. It ships no arm URDFs, saved
programs, libraries or skills. The profiles keep the rig's calibration: mount transforms,
the `<side>_gripper/tcp` frames and camera intrinsics. The three cameras publish only RGB
`image`. Each arm publishes its measured `<side>_arm/flange` pose on `pose_state` in its own
base frame (metres and quaternion xyzw); without an arm URDF, Kinex has no TF from the base to
the flange. Arm joints and the geometry used for inverse kinematics stay inside the controller.
Each gripper publishes its measured opening on `joint_state` and the HexaShell holding estimate
on `grasped`. All four actuators retain `stop`.

Both bases use the same fixed directions. Use the head camera for orientation.
The wrist views turn with the hands.

| Base axis | Positive displacement | Negative displacement |
|---|---|---|
| X | Along the table toward its far edge | Toward the head camera |
| Y | Screen left | Screen right |
| Z | Vertically up | Vertically down |

Each side accepts three `custom_interfaces/action/Json` actions.

- `<side>_arm/move` takes `delta_m` and `rotvec_rad`, XYZ vectors in the fixed base
  axes with norms up to 0.05 m and 0.35 rad. Omit either vector for zero. The rotation
  vector is the right-hand axis times the angle in radians. Positive Z is counterclockwise
  from above. Translation and rotation start at the measured `<side>_gripper/tcp`, the grip
  center, so rotating in place can move the flange.
- `<side>_gripper/grasp` takes `{}` and keeps squeezing once the reading stabilizes.
  Check `holding` and the next images to verify the grasp.
- `<side>_gripper/release` takes `{}` to open fully or an `opening` from 0 to 1.
  Both gripper actions use [HexaShell's feedback and results](#hexashell-configuration).

The move controller fixes the goal once and recomputes a local X5 inverse kinematics
solution from measured joints every 0.04 s. It limits each joint increment to 0.15 rad.
Only `reached` (within 2 mm and 0.035 rad) succeeds. The arm holds its measured
posture on `stalled`, `diverging`, `blocked` (table clearance), `dropped`,
`max_steps` (12 steps, 0.48 s), or `ended` (stop or replacement). Feedback gives
`position_error_m`, `orientation_error_rad` and `steps`. The result includes
`stop_reason`. Wait for the goal through `world/wait`, then read the poses and
images at the returned time before making the next correction.

### v10 configuration

`--config v10` is the basic configuration's devices with a tool and skill library built on them in the workspace.
Setup exports its sixteen modules as `.kinex/lib/` (`kinex.lib.tabletop`, `wrists`, `stages`, `landmarks`,
`fitcheck`, `axialmotion`, `contactmarks`, `contactpath`, `entrypoints`, `fixedaxis`, `gripmarks`, `liftmarks`,
`stageview`, `stepbudget`, `stereomarks` and `trackmarks`) and its seven skills as `.kinex/skills/<name>/SKILL.md`
(`playbook`, `visual-registration`, `staged-transfer`, `precision-fit`, `coordinated-contact`,
`contents-transfer` and `metered-contact`). Its device declarations come from basic, so
`configurations/v10/profiles.yaml` is empty. Edit the libraries and skills under `v10/workspace/` in the adapter.

### Depth configuration

`--config depth` is the basic configuration with RGB-D cameras: the arms and grippers take basic's targets on
topics, no device serves a goal, and all three cameras are RGB-D, through upstream's own depth capture.
Every camera gets the `distance_to_image_plane` annotator, which upstream's
`env_cfg/camera/camera_config.yml` carries commented out. Depth is metres along the optical
axis, rendered with each image. Each camera serves it as `<camera>/depth`: 16UC1 millimetres
registered to the image, with the same stamp and frame. The profiles state the cameras'
clipping ranges as valid ranges:

- head camera: 0.005–10 m;
- wrist cameras: 0.001–10 m. Their 0.0001 m near clip is below the millimetre encoding.

0 marks a missing sample. The adapter's `configurations/depth/profiles.yaml` holds the cameras' profile
changes, so setup and launch must name the same configuration. Upstream's policy observations
are unchanged: `vision.depth` stays off.

### HexaShell configuration

`--config hexashell` serves the arms and grippers as [HexaShell](https://github.com/HexaFuture/HexaShell)'s
RoboDojo tools move them (its `hexashell/motion/driver.py`, `ik.py` and `chain.py`, Apache License 2.0), in
place of basic's targets. Every 0.04 s step carries
joint targets for both arms and an opening for both grippers. The [planner](../simulators/robodojo/robodojo_adapter/configurations/hexashell/planner.py)
uses the same [X5 inverse kinematics](../simulators/robodojo/robodojo_adapter/configurations/hexashell/kinematics.py)
for `plan` and `move`. Neither calls cuRobo. The cameras stay RGB, as
upstream's policies see them. The frames are the rig's own: a pose is of `<side>_gripper/tcp` in
`<side>_arm/base`.

```bash
kinex-sim setup robodojo/stack-bowls --config hexashell --directory ../my-robodojo-hexashell
kinex-sim launch robodojo/stack-bowls --config hexashell --execution-mode stepped
```

| Operation | Type | What it does |
|---|---|---|
| `<side>_arm/move` | action | `{pose, path, gentle, contact, symmetric, steps, together}`: the TCP to a pose, on a straight line or a joint swing |
| `<side>_arm/home` | action | `{}`: lift if low, then swing the joints back to where the episode started |
| `<side>_arm/plan` | service | a move goal, and optionally `other`, the other arm's: what the move would do, without moving |
| `<side>_gripper/grasp`, `release` | action | close and keep squeezing; `{opening}` |
| `<side>_gripper/grasped` | topic (`std_msgs/msg/Bool`) | whether it holds what a close caught |

On the same arm, `move` and `home` can replace each other. The previous goal ends as `aborted`
with `stop_reason` set to `ended`. The next simulation step uses the new goal's first joint target.
If the other action rejects a malformed request, the current goal continues.

- **Planning.** A move solves its pose once for the arm's joints: Levenberg-Marquardt on the TCP's pose error
  from several starts (the joints now, the wrist half a turn round, the start posture, perturbations), keeping
  to the joint ranges the arms reach and out of the table: no joint within 1.5 cm of the table top, nor the
  fingertips, 1.3 cm beyond the TCP, within 1.5 mm. The nearest solution wins. A pose out of reach by at most
  2 cm and 8° is taken as a `near_miss`; one at most 5 mm too low for the fingertips is raised (`raised_m`);
  with `symmetric`, an open gripper pointing within 5° of straight down may arrive with its fingers half a turn
  round (`flipped`). Otherwise the goal ends `unreachable` as it starts, moving nothing, with the `reason` and
  the reachable `nearby`: the lowest height that clears the table, another height, a flatter pitch,
  another yaw, or the other arm.
- **Paths.** `line` solves the straight line waypoint by waypoint from the previous solution, and refuses one
  that leaves the reach, runs into the table or passes a wrist singularity. `swing` interpolates the joints
  straight to the solution, the TCP on a curve. `auto`, the default, takes the line, else a swing that stays
  within 3 cm of it and dips at most 1 cm below its lower end. A step moves the TCP at most 2 cm and 8° and a
  joint 0.15 rad at a motion's two end steps, and 4 cm, 12° and 0.22 rad between; `gentle` keeps the end pace
  all the way. After the last waypoint the arm settles for up to 8 steps.
- **Stops.** A move stops sending its plan when the arm stalls: its grasp point is more than 1.5 cm further
  behind the command than the command's own step, for two steps running, and hardly moves (`stalled`). It
  also stops when what it carries slips out, the gripper's reading falling to closed, except in the last 2 cm
  of a descent (`dropped`), and when the other arm's `together` move stops (`partner`). The arm then holds
  where it is. A move that ends more than 5 mm behind its command is `blocked`, and `held` says which way: up,
  down, back along its path or sideways; `pushing_other_arm` says the other arm is off its own command.
  `contact` turns the stops off, for a press or an insertion, and its `blocked` succeeds.
- **Grippers.** A goal sends the opening and waits until the reading stops changing, 12 steps at most. The
  reading is the opening upstream applied, which it keeps within a fifth of the range of the fingers, so fingers
  stopped on something read wider than closed: `holding` is a closed reading over 0.01, `fingers_blocked` one of
  0.78 or more, and `width_m` the gap estimated from it. A release that stops short and less than 2 cm wider
  than what was held ends `caught`: the fingers may still be on it.
- **Two arms.** Each arm has its own goal, so two moves run in the same steps. `plan` with `other` plans both
  and says in `clash` when the arms' centre lines would come closer than they start, or than 8 cm. `steps`
  stretches a move to a number of steps, so that both end together.
- **Plan.** `<side>_arm/plan` is a `custom_interfaces/srv/Json` service the backend answers between steps
  (`SimulatorBackend.services`): it runs the planning above on the measured joints and replies with the path,
  its steps and the pose it would end at, or the reason and the poses nearby. It takes no world time.

The workspace ships two function libraries, and no skills:

- `kinex.lib.arms` ([arms.py](../simulators/robodojo/robodojo_adapter/configurations/hexashell/workspace/lib/arms.py)): `move`, `move_by`, `plan`, `both` (plans both
  arms first, and with `together` stretches the shorter move), `home`, `grasp`, `release`, `grasped`, `state`,
  and the conversions `in_arm`, `hand_rotation` and `hand_angles` (HexaShell's pitch, yaw and roll of the hand in
  `world:base`). Targets are given in a frame, `world:base` by default; a motion returns its goal's result, also
  when the device aborted it.
- `kinex.lib.perception` ([perception.py](../simulators/robodojo/robodojo_adapter/configurations/hexashell/workspace/lib/perception.py)), without depth: `triangulate`, `project`, `at_height` (where a
  pixel's ray meets a level plane of known height, such as the table top), `annotate` and `tile`.

What HexaShell's tools did that this configuration does not: its `find` and `measure` outline objects with
SAM 3 and build their 3-D boxes from the outlines in several views; nothing here segments an image, so there
are no measured things, and the checks that used them are not here either (a path going into a measured thing,
which thing a blocked hand touches). Its session kept the angles last asked for and refused the first close
after an open descent that ended with the fingertips resting on something; here a move's result says
`fingertips_resting`, and a program decides.

## Timing and episodes

Physics runs at 250 Hz and one control frame is ten substeps, 0.04 seconds. Each
frame holds the commanded targets and calls upstream's `EvalEnv.take_action` with
the joint action dictionary, as RoboEnv does. It interpolates within the frame: the arms from
their measured joints, the fingers from their last commanded grip. Success is native completion and success. The reward is
upstream's episode score (`EvalEnv.run_eval`): 1 for a success; a failed graded task
keeps upstream's 0..100 score, as a reward in [0, 1); other failures score 0. A stepped run's step
limit is the native `step_lim`, the catalog's `max_steps`; a realtime run has none, and `EvalEnv`
counts against no limit. `--early-stop` ends the episode where `EvalEnv`
does: at its completion, or when a task constraint fails (a `query` or `trigger_query`
that held on more steps than its task allows, such as `push_T`'s lifted T), with that
constraint as the cause. Without it a failed constraint keeps success false and the
episode runs to its horizon.

Before the first frame the backend does what `EvalEnv.run_eval` does before its policy acts: it registers
the task's reward and score checks and, for a task whose support arm acts first (`imitate_sorting_sequence`,
`make_kong`), queues that arm's trajectory, so the arm starts in the first frame. A support arm that fails
its own move (`EvalEnv.mark_env_unstable`) makes the layout one upstream's evaluation leaves out of its
total; the episode then ends in an error, with no verdict, and not as a failure. Upstream's PhysX warning
monitor, which makes its evaluation abandon a layout whose simulation breaks, is off
(`physx_monitor_enabled`): it only watches, and a simulation that breaks fails the step.

The episode loads saved layout `ids[seed % len(ids)]`, retried up to three times
when it fails upstream's settle check, so a seed keeps its layout. Upstream's evaluation instead counts
such a layout unstable and goes on to the next, each loaded over the one before, as a retry loads it.
The first layout it loads, layout 0, is the one a retry cannot stand for: of the cataloged tasks,
`fill_egg_holder`'s fails the check when first loaded (its `egg_0_1` moves) and settles on the retry,
so its seed 0 runs a layout upstream's evaluation leaves out. Its `initialization` names
the layout (`layout_id` of `layouts`), its file and that file's SHA-256 (`layout_file`,
`layout_sha256`), and upstream's evaluation seed (`native_eval_seed`, always 0), so a harness
can check the scene it sampled before the agent starts.

**Final check.** Upstream checks an episode's ending conditions, such as both arms back at their
initial poses, at its step limit (`get_reward(final_check=True)`). A run stopped before its limit,
as an agent that ends its session early stops it, makes that check on the state it is left in,
as upstream's `EvalEnv.run_eval` does for a policy that returns early, and a task that passes it
succeeds.

**Instruction.** The episode's instructions are upstream's, drawn for its layout, so a seed
keeps them too. Upstream's policy receives two, and the
[task description](devices.md#task-description) holds both: `instruction`, a sentence in each
observation, and `detailed_instruction`, the task's description and scoring rubric in its
`extra_info`.

## Recording and checks

With `--record`, spectators `third_person`, `left_wrist` and `right_wrist` copy the
optics of the head and wrist cameras at 960×720 and follow them. One native render fills every
camera's and every spectator view's buffers, so a step renders once however many of them are read:
a frame of the three views takes about 86 ms, where a render for each took 220 ms.

```bash
pixi run --frozen -e robodojo-native smoke                       # native checks via worker processes
KINEX_SIM_ALL_TASKS=1 pixi run --frozen -e robodojo-native smoke  # every task boots Isaac (hours)
pixi run --frozen -e robodojo test-ros
kinex-sim demo robodojo --timeout 1800                # joint and grip targets
kinex-sim demo robodojo --config visual --execution-mode stepped --timeout 1800
kinex-sim demo robodojo --config hexashell --timeout 1800 # move, grasp and release goals
```

`simulators/robodojo/tests/unit/test_robodojo_catalog.py` rebuilds the four sets of device profiles from saved
geometry and checks them against the catalog. `simulators/robodojo/tests/unit/test_robodojo_hexa.py` checks the hexashell configuration's kinematics, paths
and goals on a stand-in pair of arms, without Isaac, and `tests/kinex/unit/test_arms.py` its libraries.

The native checks run the backend in worker subprocesses because Isaac's shutdown
ends its process. `test_an_episode_runs_and_scores_as_upstreams_own_evaluation` sends the basic configuration
targets through the backend, then replays them through upstream's own evaluation (`main.py`'s configuration,
`EvalEnv.reset` and `run_eval`, XPolicyLab's policy loop; `tests/native/upstream_episode.py`): every robot's
joints, every object's pose and the reward manager's counters after each frame, and the episode's success
and score, are equal, exactly. It runs one episode to its step limit and one whose policy returns early
while the support arm acts. `tests/kinex/native/test_robodojo.py` (with `KINEX_PYTHON`) checks the
exported rig's arm FK, finger links and camera mounts against Isaac.
