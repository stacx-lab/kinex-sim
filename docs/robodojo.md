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
kinex-sim launch robodojo/stack-bowls --config goals --execution-mode stepped --timeout 1800
```

`robodojo` selects `pack_objects_into_box`. Each `*_random` variant
(`robodojo/make-toast-random`) is upstream's own task with its own saved layouts and the base
task's step limit. Three competition tasks (`imitate_sorting_sequence`, `make_kong`,
`play_tic_tac_toe`) add a Franka support arm that the native environment drives;
it is not a device.

## Native worker

Isaac Sim 5.1 publishes Python 3.11 wheels only, while ROS Jazzy from RoboStack is
Python 3.12. The world node therefore runs in the `robodojo` environment (the
shared ROS environment) and proxies `kinex_sim_robodojo.backend.RoboDojoSim`,
which runs on the main thread of a worker process in `robodojo-native` (Python
3.11, Isaac Sim 5.1, CUDA 12.8 torch 2.7, RoboEnv's pins). Calls are sequential
over a private socket, so the ROS clock, waits and device semantics are the same
as for in-process simulators; a dead worker stops the graph. The worker sees
only one GPU, the first in `CUDA_VISIBLE_DEVICES` (default 0), and renders on its
Vulkan device: on IOMMU hosts Kit otherwise validates peer-to-peer access between
every GPU, holding each for minutes. It imports torch before Kit starts, since
torch's bundled OpenMP needs static TLS that Kit's plugins would otherwise use up.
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

| Device | Interfaces |
|---|---|
| `world` | `world/now`, `world/wait`, `world/stop`, `/clock`, `world/spectator/*` while recording |
| `left_arm`, `right_arm` | `<arm>/joint_state`, `<arm>/pose_state`, `<arm>/joint_target`, `<arm>/stop`; `<arm>/move` in place of `<arm>/joint_target` with `--config goals` |
| `left_gripper`, `right_gripper` | `<gripper>/joint_state`, `<gripper>/target`, `<gripper>/stop`; `<gripper>/grasp` and `<gripper>/release` in place of `<gripper>/target` with `--config goals` |
| `head_camera`, `left_camera`, `right_camera` | `<camera>/image`, `<camera>/camera_info`; `<camera>/depth` with `--config depth` |

Both arms keep upstream's joint names `joint1..joint6` (radians; native limits
±10 rad for joints 1–5 and ±3.14 for joint 6); the device disambiguates them.
Targets on topics command the devices by default, the [basic configuration](#basic-configuration): upstream's
`<side>_arm_joint_state` action entries and its normalized `<side>_ee_joint_state`
value. `--config goals` gives them [goals](#goals) instead. A gripper's position runs from 0 (closed) to 1 (open), mapped by `gripper_scale`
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

In the goals configuration the rig ships
`kinex.lib.perception` (`configurations/goals/lib/perception.py`, `.kinex/lib/perception.py` in an exported
workspace),
uni-robot-agent's `locate(method=triangulate)` for these cameras:
`triangulate(views, frame)` takes the pixels of one point in two or more views, each `(camera, [u, v])`
or `(camera, [u, v], image or stamp)`. Each ray comes from the camera's profile geometry and its tf pose
at that stamp, so a wrist camera serves from any arm pose. The point is valid when the rays are at least
1° apart, it lies in front of every camera, and it reprojects within 3 px of every pixel.

The flange is `link6`, upstream's `ee_link` and cuRobo's tool frame, and `pose_state` reports its
measured pose in `<arm>/base`. Move goals control the TCP, `<gripper>/tcp`, as uni-robot-agent's
`move` controls its grasp site.

### Basic configuration

Basic is the default: no `--config`, `--config default` and `--config basic` all select it. It commands the
devices on topics, with upstream's own action entries: each arm takes `<arm>/joint_target` and each gripper
`<gripper>/target`, and no device serves a goal. The rig's device profiles are basic's, so its
`configurations/basic/profiles.yaml` changes none of them, and it ships no library.

### Goals

With `--config goals` each arm and gripper takes goals in place of targets, the stepped, closed-loop counterparts
of uni-robot-agent's `move`, `grasp` and `release` tools. The rig's `configurations/goals/` holds these profile
changes and the library above. They are `custom_interfaces/action/Json` actions of this backend's own
(`kinex_sim_robodojo.move` and `grip`): a goal, its feedback and its result are JSON objects, the backend
advances each goal inside its step, and the world only carries them (see
[Actions](adding-a-simulator.md#actions)). A goal ends other goals of its device, and a stop ends it.
Nothing plans a path around objects.

`<arm>/move` takes uni-robot-agent's `move` parameters for one arm,
`{pose, profile, position_tolerance_m, orientation_tolerance_rad, max_steps}`: the pose of
`<gripper>/tcp` to reach, `[x, y, z, qx, qy, qz, qw]` in `<arm>/base`; a gear, uni-robot-agent's motion
profile; tolerances that replace the gear's, 0.001–0.1 m and 0.02–0.5 rad; and the most frames the goal
takes, 1–24 and 24 by default.

| `profile` | Most a 0.04 s frame moves the TCP | Reached within |
|---|---|---|
| `standard` (default) | 4 cm | 0.03 m, 0.1 rad |
| `approach` | 4 cm | 0.02 m, 0.05 rad |
| `precision` | 1 cm | 0.005 m, 0.05 rad |

1. Each frame commands a TCP pose at most the gear's step from the measured one, uni-robot-agent's
   waypoint: the TCP turns toward the goal's orientation by at most the angle that sweeps the flange,
   0.150 m away, through half the step (0.13 rad at 4 cm, 0.033 rad at 1 cm), and moves on the straight
   line to the goal by what the sweep leaves of the step. A blocked TCP is never driven far past where
   it is.
2. cuRobo's `InverseKinematics`, the solver upstream's `ee_pose` action uses (32 seeds, self and table
   collision, 1 mm and 0.02 rad), solves the flange of that pose from the measured joints
   (`RoboDojoSim.joint_step`); when none of its solutions can be taken, one with 128 seeds and the same
   settings solves it again, as uni-robot-agent's adapter does.
   Of its solutions, the one nearest the measured joints is taken that lies within the joint limits, a
   whole turn nearer where they allow, asks no joint for more than 1 rad, and has a joint path, sampled
   every 0.025 rad, that passes cuRobo's self and table constraints. These checks follow
   uni-robot-agent's RoboDojo adapter, with the nearest solution in place of cuRobo's first. A joint
   asked for more than a frame's 0.2 rad (the X5 actuators' 5 rad/s `velocity_limit_sim`) saturates, and
   the next frame goes on from where the arm is.
3. The goal is judged after each frame, never before the first, as uni-robot-agent's `move` is. It
   succeeds, the arm holding its last step, once the TCP is within the tolerance of the pose
   (`stop_reason` `reached`) or after `max_steps` frames (`max_steps`, message "reached max_steps"),
   whose errors say how far it still is from the pose.
4. It is aborted, the arm holding its measured joints, when the TCP moves away from the pose on two
   frames running (`diverging`: its distance in metres plus a tenth of its radians grows by more than
   0.01 each time), when it stalls (over four frames it gains less than a tenth of the tolerance), or
   when a frame has no IK solution (`unreachable`). A cancel, a newer goal or a stop ends it the same way
   (`ended`). The result's `message` says why and how far from the pose it ended; the result also gives
   the measured TCP `pose`, `position_error_m`, `orientation_error_rad`, `steps` and `recovered`.
5. Before a goal is unreachable it is recovered, once, as uni-robot-agent recovers a move
   (`kinex_sim_robodojo.region`): the TCP goes on to a pose the arm can reach within 80% of the
   goal's tolerance, and still arrives when it is within the tolerance of the goal's own pose. That
   pose is the TCP of one of the IK's own solutions for the goal, converged or not, that
   cuRobo's constraints allow; failing one, of the joints nearest the measured ones that a search
   finds, by the arm's kinematics from `X5A.urdf` and within 10 s of wall time. No world time passes
   meanwhile.

A frame that moves a TCP too far ends goals as `unsafe_motion`: more than 0.2 m or 0.8 rad for an arm
its goal moves, which ends that goal; more than 0.05 m or 0.25 rad for an arm that holds still, which
ends every goal that runs, a gripper's too.

`<gripper>/grasp` takes `{}` and closes: it commands the closed value, which lies past the finger stop
to squeeze, and keeps it. `<gripper>/release` takes `{opening}`, a grip joint position, fully open by
default. A goal ends once the opening is within 0.02 of its target, about 2 mm of pad gap (`reached`:
for a grasp, nothing is between the fingers), once the fingers gain less than 0.005 on it over eight
frames (`stalled`: for a grasp, they have stopped on an object), or after 24 frames (`late`). A grasp
succeeds reached or stalled, a release only reached. The result gives `stop_reason`, the measured
`opening` and `steps`. The arms hold while a gripper goal runs: nothing moves them.

Sending a goal advances no time. Send both arms their goals, then wait on the world: a wait ends on the
frame a goal ends and names it, so waiting for goals costs no more budget than their motion (see the
shared [wait semantics](README.md)). A client that gives up on a goal cancels it.

The joints run through `EvalEnv.take_action`, as joint targets do, so evaluation and scoring are
unchanged. To solve them, Kinex-Sim builds upstream's cuRobo planner for the arms, as upstream's
evaluation does by default (`need_planner`). RoboEnv's adapter, whose arms took joints only, skipped it.
`robodojo-native` carries cuRobo's `[cu12]` extra (`cuda-core`), as upstream's install does, because the
planner compiles its kernels through it.

### v10 configuration

`--config v10` is the basic configuration's devices with a tool and skill library built on them in the workspace.
Setup exports its sixteen modules as `.kinex/lib/` (`kinex.lib.tabletop`, `wrists`, `stages`, `landmarks`,
`fitcheck`, `axialmotion`, `contactmarks`, `contactpath`, `entrypoints`, `fixedaxis`, `gripmarks`, `liftmarks`,
`stageview`, `stepbudget`, `stereomarks` and `trackmarks`) and its seven skills as `.kinex/skills/<name>/SKILL.md`
(`playbook`, `visual-registration`, `staged-transfer`, `precision-fit`, `coordinated-contact`,
`contents-transfer` and `metered-contact`). The arms and grippers take basic's targets, and the backend runs it as
basic. The rig's `configurations/v10/` holds its `lib/` and `skills/`, and a `profiles.yaml` that, as basic's,
changes no profile.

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

0 marks a missing sample. The rig's `configurations/depth/profiles.yaml` holds the cameras' profile
changes, so setup and launch must name the same configuration. Upstream's policy observations
are unchanged: `vision.depth` stays off.

### HexaShell configuration

`--config hexashell` serves the arms and grippers as [HexaShell](https://github.com/HexaFuture/HexaShell)'s
RoboDojo tools move them (its `hexashell/motion/driver.py`, `ik.py` and `chain.py`, Apache License 2.0), in
place of basic's targets and of the goals configuration's goals, uni-robot-agent's. The devices and the native action are the same: every 0.04 s step carries
joint targets for both arms and an opening for both grippers. What differs is how a goal becomes those targets
(`kinex_sim_robodojo.hexa` and `hexa_goals`), and that cuRobo is not asked. The cameras stay RGB, as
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

- `kinex.lib.arms` (`configurations/hexashell/lib/arms.py`): `move`, `move_by`, `plan`, `both` (plans both
  arms first, and with `together` stretches the shorter move), `home`, `grasp`, `release`, `grasped`, `state`,
  and the conversions `in_arm`, `hand_rotation` and `hand_angles` (HexaShell's pitch, yaw and roll of the hand in
  `world:base`). Targets are given in a frame, `world:base` by default; a motion returns its goal's result, also
  when the device aborted it.
- `kinex.lib.perception` (`lib/perception.py`), without depth: `triangulate`, `project`, `at_height` (where a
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
kinex-sim demo robodojo --config goals --timeout 1800 # move, grasp and release goals
```

`simulators/robodojo/tests/unit/test_robodojo_hexa.py` checks the hexashell configuration's kinematics, paths
and goals on a stand-in pair of arms, without Isaac, and `tests/kinex/unit/test_arms.py` its libraries.

The native checks run the backend in worker subprocesses because Isaac's shutdown
ends its process. `test_an_episode_runs_and_scores_as_upstreams_own_evaluation` sends the basic configuration
targets through the backend, then replays them through upstream's own evaluation (`main.py`'s configuration,
`EvalEnv.reset` and `run_eval`, XPolicyLab's policy loop; `tests/native/upstream_episode.py`): every robot's
joints, every object's pose and the reward manager's counters after each frame, and the episode's success
and score, are equal, exactly. It runs one episode to its step limit and one whose policy returns early
while the support arm acts. `tests/kinex/native/test_robodojo.py` (with `KINEX_PYTHON`) checks the
exported rig's arm FK, finger links and camera mounts against Isaac.
