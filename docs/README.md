# Design and usage

Kinex-Sim exposes public robotics simulators, currently ABC, LIBERO, RoboTwin,
RoboDojo, RoboCasa, BEHAVIOR, HandsOn, RoboLab and BiDex-100, as managed ROS 2 graphs. It uses native ROS topics,
services and actions, with no HTTP or WebSocket bridge. The command-line environment stays
separate from simulator environments.

## Setup and lifecycle

Linux x86-64, Git, uv, Pixi, and an EGL-capable graphics driver are required.
ROS Jazzy and Python 3.12 come from the locked RoboStack/Pixi environment; a system
ROS installation is not required. Every graph serves the world's `custom_interfaces` services,
which Kinex-Sim builds from `ros2/custom_interfaces`.

```bash
bash tools/bootstrap.sh
source .venv/bin/activate
kinex-sim prepare abc
kinex-sim tasks list --simulator abc
kinex-sim launch abc/put-plastic-bottles-in-bin --execution-mode stepped --detach
kinex-sim status RUN_ID
kinex-sim exec RUN_ID -- ros2 node list
kinex-sim exec RUN_ID -- python controller.py
kinex-sim stop RUN_ID
```

`prepare SIMULATOR` synchronizes the pinned source (and any pinned nested sources,
such as RoboDojo's Isaac Lab and cuRobo forks), prepares assets for every cataloged
task, builds the ROS overlay with Kinex-Sim's interfaces, and checks readiness. `--task TASK` restricts asset preparation to a single task. Repeat
preparation reuses source and assets. `doctor SIMULATOR [--task TASK]` checks
readiness without installation or downloads. Preparation refuses to modify
environments used by active managed runs.

For a container sharing an existing asset store, split preparation into two stages.

1. Build the image with `kinex-sim prepare SIMULATOR --runtime-only`. This installs
   environments, pinned source and the ROS workspace. The command succeeds with
   `runtime_installed: true` and `ready: false` until assets are linked.
2. Mount the host's `.runtime/assets/SIMULATOR` read-only at
   `/opt/kinex-assets/SIMULATOR` and set `KINEX_SIM_ASSET_ROOT=/opt/kinex-assets`.
   Run `kinex-sim prepare SIMULATOR --assets-only` in that installed runtime to
   create the links, record task metadata and check readiness. Retain the prepared
   runtime and restore the mount at the same absolute path for every launch.

On a writable store the second stage can populate missing assets. Prepare the store
on the host before mounting it read-only. Keep the runtime, workspaces, and logs
writable and private to each container. If a simulator uses another simulator's
asset packs, mount those subdirectories as well. Packages are published readable by
every user. `KINEX_SIM_ASSET_SEED` imports unpacked files by moving them and is
unsuitable for a shared read-only store.

`launch` accepts `SIMULATOR/TASK`, an unambiguous native task name or task slug,
or a simulator's default-task alias. It takes `--execution-mode`, `--seed`, `--config`,
`--early-stop`, `--domain-id`, `--timeout`, `--record DIR` and
`--record-type`. It requires preparation; launch never downloads assets.
A simulator that serves alternative device sets names them in its manifest's
`configurations`, and `--config NAME` selects one, such as LIBERO's [`visual`](libero.md#visual-configuration)
(absolute `gripper/tcp` targets and calibrated RGB views), RoboDojo's `depth` (basic with RGB-D
cameras), its `hexashell`
(HexaShell's goals for its arms and grippers) or its `v10` (basic with a tool and skill library), RoboCasa's
`handcrafted` (goals for its arm and gripper through upstream's own controllers), its `hexashell` (HexaShell's goals
for every actuator and two function libraries) or its `v10` (basic with a tool and skill library), or
RoboTwin's `goal` (goals for its arms and grippers beside joint and grip targets).
Every simulator uses its `basic` devices by default. Omitting the flag, `--config default`
and `--config basic` select the same devices. Launch refuses any other name the
simulator does not declare. `setup` takes the same flag, so export a workspace in the
configuration you launch.
A simulator that selects scenes in its own terms names them in its manifest's
`scene_options`, and launch takes those as flags: RoboCasa's `--split`,
`--layout-id` and `--style-id` (see its page). Launch passes the ones given to the
backend, which checks them, and refuses any the simulator does not declare; the seed
selects the rest of the scene.
Launch remains in the foreground unless `--detach` is supplied. Ctrl-C stops the
complete graph. A stopped world finishes its step, makes its final checks and writes its
record. After 30 s (`STOP_S` in `runs/processes.py`) a second signal interrupts whatever still
runs, and the record is written without the final checks; 10 s later the world is killed.
Detached launch returns once the world node, its clock and wait
service are discoverable and, when recording, the recorder holds every initial
frame. Startup failures stop the graph and retain logs.

Each run leases a separate ROS domain, which no other user or checkout on the host can lease
meanwhile; `--domain-id` selects one explicitly. A run sets `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`,
so only programs on its host find it. To reach it from another host or container, set the variable
to `SUBNET` for the launch, as a shell that has sourced ROS already does. A graph secured by
`ROS_SECURITY_ENABLE=true` keeps ROS's default range, since its keys decide who joins. `exec` supplies the selected
environment, ROS overlay and domain while preserving arguments and exit status.
External controllers must enable `use_sim_time` themselves. Runs retain logs and
metadata under `.cache/kinex-sim/runs/<id>/`, including each run's ROS logs and
temporary files. The graph, recorder, probes and `exec` commands share that run's
`ROS_HOME`, `ROS_LOG_DIR` and `TMPDIR`. `status` and `stop` can omit the run ID when
exactly one live run exists. Process identity checks prevent signalling reused PIDs.

Management commands accept `--project` and `--json`.

### Isaac Sim 5.1 startup

RoboDojo, HandsOn, RoboLab and BEHAVIOR use Kit's default RTX allocation settings.
On our NVIDIA L40S host with driver 595.112.07, Isaac Sim 5.1 can
segfault in `librtx.scenedb.plugin.so` during startup. On this host, prefix
the launch command with the following Kit environment variable. Pick the
command for the simulator you want to run.

```bash
env OMNI_KIT_rtx-transient_resourcemanager_maxCommittedResourceAllocationSize=3221225472 kinex-sim launch robodojo --config hexashell
env OMNI_KIT_rtx-transient_resourcemanager_maxCommittedResourceAllocationSize=3221225472 kinex-sim launch handson
env OMNI_KIT_rtx-transient_resourcemanager_maxCommittedResourceAllocationSize=3221225472 kinex-sim launch behavior
```

Use `env` because the hyphen in `rtx-transient` is invalid in a Bash variable
name. The setting applies only to that command and its child processes.
Omit the prefix on unaffected machines. The same prefix works before
`pixi run --frozen -e handson-native smoke` and other native test commands.

The value is in bytes and limits each RTX resource allocation to 3 GiB.
The worker can use more GPU memory across multiple allocations. We also tried
4 GiB, which allowed startup but produced a nearly uniform wrist image in
HandsOn's `t24` task. At 3 GiB the wrist images matched their camera profiles.

## Runtime architecture

| Layer | Responsibility |
|---|---|
| `src/kinex_sim/cli`, `catalog`, `provisioning`, `runs`, `recording` | Discovery, source/assets, environments, run supervision, recording |
| `src/kinex_sim/core`, `runtime` | Backend/device contracts, commands, action execution, stepping, wait scheduling |
| `src/kinex_sim/manipulation.py` | Shared pose utilities and goal validation, plus the move and grip controllers for RoboCasa |
| `ros2/kinex_sim_runtime` | The world node, device endpoints, observation publication, shared launch files |
| `simulators/<sim>` | Native backend, asset preparation, catalog, demo and tests |
| `simulators/<sim>/<sim>_adapter/configurations/<name>` | Device operations, configuration profile patches and optional client libraries |
| `tools/robots` | Rig builders that measure device profiles and URDFs from each simulator |
| `simulators/<sim>/rigs/<rig>` | Robot rigs: device profiles and URDFs; see [Devices and robot catalog](devices.md) |
| `third_party/<sim>`, `patches/<sim>` | Pinned upstream source and explicit patch series |

Each simulator uses `<sim>_adapter` for its Python and ROS package. After updating a checkout
with an older ROS build, run `kinex-sim prepare <sim> --task <task>` for the simulator and task you use.
The simulator names, task and robot IDs, and CLI configuration names stay the same.

A run has one process containing a `world` node that hosts every device's
endpoints: `<device>/...` for each arm, gripper and observation camera, plus the
world clock, waits, stop and, when recording, spectator streams. A simulator
whose native stack cannot share the ROS interpreter declares `native_environment`
and `native_backend` in its manifest: the world node then holds a proxy
(`kinex_sim.core.worker`) and the backend runs on the main thread of a worker
process in that environment. Calls are sequential over a private socket; arrays
cross it independently of the NumPy versions on either side, and the first call that finds
the worker dead terminates the graph like an executor failure. World owns
the backend, stepping and clock; native judging stays internal. Frame publication
and composition are a client's, from the profiles' frames and URDFs.

The main thread exclusively creates, loads, steps, renders and destroys native
objects. ROS callbacks queue functions that the main thread runs between steps, so
they never read native state. Wait handlers await futures, so pending waits cannot
exhaust executor workers. State and camera publication happen on the owner thread
before a step's waits complete. Spectator frames are handed to a timer that
publishes only the latest one, so reliable DDS writes cannot block physics. DDS
delivery to remote subscribers remains asynchronous; a wait response is not an
acknowledgement of remote image delivery. An executor callback failure terminates
the graph instead of leaving an unresponsive simulation running.

## Timing and public interfaces

`--execution-mode realtime` is the default: the world keeps advancing whether or not a client
waits, each step right after the last. The simulator alone sets its speed: world time is not matched
to wall time, and may pass faster or slower. `stepped` advances only while an admitted wait needs more
simulation time. Commands, zero waits, discovery, and camera reads do not step.
Both modes retain the backend's native control period and physics decimation.

The world serves the operations Kinex's world device declares, the same in both modes: `world/now`,
`world/wait` and `world/stop`. The wait (`custom_interfaces/srv/Wait`) takes `seconds` of world time and
replies `success`, `message` and `time_s`, the world time reached. The wait completes when its time
is up or a device goal ends. The `ended` field lists each goal that ended since the previous reply
by ID, including all goals that ended on the same control step. Each ID appears once. If a goal
ended between waits, the next wait returns immediately. To wait for a goal alone,
send infinite `seconds`. This returns immediately when no goal is running. Sending a goal advances no time.
`world/now` (`custom_interfaces/srv/Now`) replies `time_s` and the episode budget,
`used_s` and `max_s`, the seconds of world time the episode has used and is allowed
(control steps times the control period; `max_s` inf without a step limit). Only a
stepped run has a budget; a realtime run replies NaN for both. A wait rounds up to whole
native control steps, a millionth of a step counting as none, so a wait computed from the
world's own time is due on its step; a wait of no seconds is immediate, an observation barrier;
negative or NaN seconds fail. Waits are sequential: a wait requested while another is pending is
rejected, and `world/stop` (`std_srvs/srv/Trigger`) cancels the pending one. A run
is one episode, of the task, seed and scene options it was launched with. There is no reset: to
start over, stop the run and launch another. A stepped run's step limit is its task's
`max_steps` in the simulator's task catalog (`simulators/<sim>/tasks.toml`), upstream's
evaluation horizon, which `kinex-sim tasks list --json` lists before any launch; a task without
one has no limit. A realtime run has no step limit: world time
passes whether or not anyone spends it. An episode ends at its step limit, if it
has one, or when a simulator step fails. Launched with `--early-stop`, it also ends where
its simulator's own evaluator ends one. This includes success for every simulator and
native task failures for ABC's `ball_tray_balancing`, RoboDojo, HandsOn and
[RoboLab](robolab.md#standard-evaluation-protocol). The record gives the `reason` as
`success`, `failure` with the native `cause`, `timeout`, `error` with the error of a failed step,
or `stopped` for a run stopped before its episode ended, with the `error` that stopped it,
if one did. `first_success_step` is the step of the first success either way, and
`early_stop` says how the run was launched. On the final step, a pending wait succeeds if its
time is up or a goal ends. Otherwise it fails. Either way the reply includes `the episode has ended`.
Goals that finish on that step keep their own results. The world aborts any remaining goals with
`the episode has ended`. Only the evaluator's record gives the reason. If a simulator normally
checks the final state at the step limit, it also checks the state left by an earlier manual stop.
RoboDojo checks ending poses, for example. The record's `final_checked` field indicates whether
these checks ran at shutdown. A wait admitted before a client times out stays pending until it completes
or `world/stop` cancels it; abrupt process loss may prevent a response, so use wall
timeouts.

```python
from kinex_sim.clients import WorldClockClient
world = WorldClockClient(node)
result = world.wait(1.0, timeout_s=30.0)  # a second of world time; the node is not attached to an executor
assert result.success, result.message
```

The ROS graph inventory remains fixed during a run. Native evaluator results are
available to the operator through `kinex-sim judge RUN_ID`; task instructions and
evaluator state are not published. The run log states the episode's task description, the
instructions upstream's evaluator gives its policy, and `kinex-sim describe --domain-id N`
prints it for the live run on that domain (see [Task description](devices.md#task-description)).

Arms accept `trajectory_msgs/msg/JointTrajectory` on `<arm>/joint_target`:
position-only points over every arm joint, strictly increasing times ending within
120 seconds, and a start that is now or later. Joint names are unique within a
device; two arms may keep the same native names. An arm the simulator commands by the
pose of its tip link, as HandsOn's arms, RoboLab's under `--config abs_ik` and LIBERO's under `--config osc` are, takes instead a
`trajectory_msgs/msg/MultiDOFJointTrajectory` of tip poses in `<arm>/base` on
`<arm>/pose_target`, timed alike, and reports the measured tip on `<arm>/pose_state`
(`sensor_msgs/msg/MultiDOFJointState`). [RoboDojo's HexaShell configuration](robodojo.md#hexashell-configuration)
and [RoboCasa's handcrafted configuration](robocasa.md#handcrafted-configuration) provide Json actions for `move`, `grasp` and `release`.
By default both take joint and grip targets. Under `--config goal`, RoboTwin's arms and grippers take such
actions beside their targets: `<arm>/move` takes the TCP to a pose through the arm's joints (see
[RoboTwin's goal configuration](robotwin.md#goal-configuration)). Grippers accept a
`std_msgs/msg/Float64` position on `<gripper>/target`, in each simulator's native
command units (LIBERO's finger metres; the normalized 0..1 opening of ABC, RoboTwin
and RoboDojo; RoboCasa's integrated -1..1 command; BEHAVIOR's smooth -1..1 R1Pro command).
Mobile bases (`locomotion` devices) accept a body-frame `geometry_msgs/msg/Twist` on `<base>/velocity`,
held for 0.5 s of world time after the last one, and publish `nav_msgs/msg/Odometry`
on `<base>/odometry`. Invalid targets are logged
and rejected; a target within 0.001 (rad or m) of a limit, such as a measured
position slightly past it, is held at the limit. A topic publisher gets no reply,
so the message of the next wait's reply names each refused command's topic
and reason, once (at most five kinds, then a count). A refusal also ends the pending
wait at once, as does one made before a wait and not yet reported: the reply has
`success` false, `ended early by a refused command`, and the `time_s` it reached. The rest
of the wait is never stepped, so in stepped mode it costs no budget. A zero wait, an observation barrier, still succeeds and names
the refusals. The latest valid target is
held until replaced or stopped. `<device>/stop` holds the measured position; a gripper's
stop keeps its applied grip target, so a held object stays gripped, and a base's stop
commands zero velocity. Each command
subscription is created before its device's stop service. Cameras publish RGB8
`Image` on `<camera>/image` and `CameraInfo`; frames are `<camera>/base`. RGB-D
cameras (`rgbd` devices) add registered `<camera>/depth` (16UC1 millimetres along the
optical axis, 0 invalid) with the same stamp as its image. Frames are reliable and
render only for subscribers: once per camera sample (30 per simulated second, unless the
simulator sets fewer, as HandsOn's 2 for its seconds-long renders), and at once for each new
subscriber, so subscribing reads the current frame even while a stepped world is
paused, without advancing time. There is no capture service. All observations
use simulation timestamps and ROS optical frame conventions, with the principal
point at `(width-1)/2, (height-1)/2`.

## Spectator streams and managed recording

Spectators exist only for recording: `launch --record DIR` enables them at 10
simulation-time FPS and 960×720. They use separate render targets and never resize
observation cameras. World publishes each view at
`world/spectator/<view>/{image_raw,camera_info}` with reliable, depth-one,
transient-local QoS: initial frames are available to matching late subscribers,
and slow consumers do not accumulate an unbounded queue. Sampling includes the
initial state and follows native control boundaries, skipping missed sample
deadlines. Paused stepped worlds produce no repeated frames. Every recording ends with
the state its episode ends in: when the episode ends, or when the run stops an open
episode, the world samples its spectators once more unless its latest sample already
shows that state (not after a failed step, whose backend may be broken).

A stepped recording is synchronous: the recorder acknowledges, on
`world/spectator/acknowledged`, the latest stamp it holds for every view, and the world
takes no step while its latest sample is unacknowledged, so no frame is dropped; the
encoder queue waits instead of dropping too. Stepping only waits wall time, never world
time. During stepping, 60 s without an acknowledgement stops the world and fails the run.
At episode end or shutdown, the world waits up to 10 s of wall time for confirmation of the
final frame, even if it was already sampled on schedule. A timeout fails the recording and run
while preserving the simulator's evaluation. Realtime recording never waits for acknowledgements
and can drop frames.

```bash
kinex-sim launch abc/pouring --execution-mode stepped --detach --record ./recordings/pouring
kinex-sim launch abc --record ./recordings/bag --record-type bag
kinex-sim launch abc --record ./recordings/both --record-type both
kinex-sim launch abc --record ./recordings/wrist --record-views wrist --record-size 640x480 --record-rate 5
```

`--record-type` accepts `mp4` (default), `bag`, or `both`. By default every view the
simulator offers is recorded at 960×720, 10 frames per world second, H.264 CRF 20.
`--record-views NAME,...` records only the named views; the simulator sets up no
others, so they cost no rendering. `--record-size WxH` (16×16 to 3840×2160),
`--record-rate HZ` (at most 50) and `--record-quality CRF` (0–51, lower is sharper)
change the rest. Each of these options requires `--record`.
Paths are relative to the invoking terminal, including with `--project`. The output
directory must be new or empty; existing recordings are never overwritten. The CLI
prints its absolute path and includes `recording_dir` in JSON output. `status`
includes current recording metadata. Recording also works with `demo`.

MP4 produces one H.264 file per view, such as `third_person.mp4`. Each view has
camera calibration, a frame/timestamp journal and an encoder log beside its video.
Bag mode writes MCAP under `DIR/bag/`, containing all world spectator images,
calibration topics and the clock. Both mode writes both representations.
RoboStack supplies rosbag2; Pixi supplies FFmpeg.

The recorder is a separate ROS process in the run's domain. Launch waits for
calibration, clock, and the initial frame of every spectator view before allowing
any physics steps. The world's waits still control stepped execution; recording itself
never advances simulation. MP4 timing follows simulation timestamps: paused
thinking time adds no footage, and missing sampling intervals hold the last frame.
Odd image dimensions are padded to even dimensions for H.264. Each view is one
file, `<view>.mp4`. Bags preserve the original simulation stamps.

Ctrl-C in foreground mode or `kinex-sim stop RUN_ID` stops the producer, drains the
recorder and finalizes files. Encoder workers drain concurrently under one shutdown
deadline. Recording metadata is written only when it changes. A recorder failure
fails the run and stops the simulation. Forced termination may leave partial output.
`recording.json` records completion, errors, whether it was synchronous (`sync`),
received frames, encoder-queue drops and each view's file (`segments`); check it before
treating a recording as complete. `kinex-sim describe` states a run's recording settings.

## Sources, caches and extension

Simulator manifests declare source URL and immutable commit. Preparation clones
into `third_party/` without requiring a parent Git repository, and refuses sources
with tracked changes. It exports the pinned tree and applies ordered patches in
`.runtime/`. Source or patch fingerprint changes require removing that simulator's
generated source before repreparing; assets stay cached. Export/patch failures
never publish a partial tree.

Downloads use file locks, atomic extraction and upstream checksums where supplied. A download cut
off is an error, and the next preparation resumes it.
`KINEX_SIM_ASSET_SEED=DIR` adopts an existing, already extracted asset depot laid
out by simulator (`DIR/<simulator>/...`): each file is verified against its pin
and then renamed into the store, so it must share the store's filesystem. A seeded
preparation never downloads; a missing or mismatched file is an error.
Packages without upstream checksums record an observed digest without claiming
verification. Assets default to `.runtime/assets`; `KINEX_SIM_ASSET_ROOT`
overrides that location. The CLI's managed Python lives in `.runtime/python`.
Both are shared by all jobs in this checkout. CLI-managed tool caches, temporary
files and ROS logs are checkout-local; HOME is unchanged.

There is no automatic pruning, log truncation or history retention limit.
`.cache/kinex-sim` contains disposable run history, logs, temporary files and
rebuildable tool caches. Stop all managed runs and other commands using this
checkout before removing it; to remove one finished run's history, delete
`.cache/kinex-sim/runs/RUN_ID` after that run and its `exec` commands stop. Keep
`.runtime`, `.venv`, `.pixi`, `.workspaces` and `third_party`; they contain the
prepared installation. Recordings stay in the directory passed to `--record`.

To add a simulator, follow [Adding a simulator](adding-a-simulator.md), the full procedure. In short:
implement `SimulatorBackend` (`src/kinex_sim/core/backend.py`)
and register a lazy `kinex_sim.backends` entry point (a `WorkerBackend` subclass
for a native worker). Supply an `ActionLayout` whose commands are positions in
feedback units (or, for a base's velocity group, body velocities whose feedback is
odometry; for a pose group, its tip pose, passed to `step(action, poses)` with
`tip_pose(group)` measuring it), any ROS [actions](adding-a-simulator.md#actions) it executes itself, a `device_inventory` naming its devices by type (`joint`,
`gripper`, `locomotion`, `rgb`, `rgbd`), each camera's image size and intrinsics
(`intrinsics(camera)`: width, height, fx, fy, cx, cy) and `SpectatorView` settings, and
declare the inventory in the manifest's `[devices]` table. A manifest's `install`
lists the generated tree's directories installed editable without dependencies
(default `["."]`; `[]` imports the tree in place).
Native methods run only on the owner thread. New device kinds require an explicit
contract and endpoint implementation. Provide a manifest, task catalog, independent
Pixi environment, asset preparer and checker, demo, a catalog rig built by
`tools/robots`, and unit/native/geometry/ROS tests.

## Verification

`--frozen` keeps `pixi.lock` as committed. Without it, some pixi versions rewrite the lock's
platform names; Kinex-Sim identifies the lock by what it locks, so that alone does not make a
prepared simulator stale, but the working tree no longer matches the commit.

```bash
pixi run --frozen test
pixi run --frozen -e abc smoke
pixi run --frozen -e abc test-ros
pixi run --frozen -e libero test-ros
pixi run --frozen -e robotwin smoke && pixi run --frozen -e robotwin test-ros
pixi run --frozen -e robodojo-native smoke && pixi run --frozen -e robodojo test-ros
pixi run --frozen -e robocasa smoke && pixi run --frozen -e robocasa test-ros
pixi run --frozen -e behavior-native smoke && pixi run --frozen -e behavior test-ros
pixi run --frozen -e handson-native smoke && pixi run --frozen -e handson test-ros
pixi run --frozen -e robolab-native smoke && pixi run --frozen -e robolab test-ros
pixi run --frozen -e bidex smoke && pixi run --frozen -e bidex test-ros
pixi run --frozen -e abc python -m pytest -q tests/integration
kinex-sim demo abc
kinex-sim demo libero --execution-mode realtime
kinex-sim demo robotwin
kinex-sim demo robotwin --config goal
kinex-sim demo robodojo
kinex-sim demo robodojo --config hexashell
kinex-sim demo robocasa
kinex-sim demo robocasa --config handcrafted
kinex-sim demo behavior --timeout 1800
kinex-sim demo handson --timeout 1800
kinex-sim demo robolab --timeout 1800
kinex-sim demo robolab --config abs_ik --timeout 1800
kinex-sim demo bidex
```

None of the commands above needs Kinex. The checks that do are together in `tests/kinex`
and run on their own; see [Kinex compatibility checks](kinex.md#compatibility-checks).

On pushes to `main` and pull requests, `ci.yml` runs the unit tests, `ruff check` and the
comparison of `custom_interfaces` with Kinex's. For a paired interface change, use the
same branch name in both repositories. Pull requests from this repository check that
Kinex branch when it exists. All other runs compare against Kinex's default branch.

Unit tests cover the command buffer, scheduling, the robot catalog, source
preparation and caches. Native checks compare actions and timing with upstream and
verify spectator state/image isolation. ROS checks verify the device endpoints,
waits, stops and spectator streams in both modes on the synthetic backend,
ABC, LIBERO, RoboTwin, RoboCasa and BiDex-100, and RoboDojo, BEHAVIOR, HandsOn and RoboLab through their native workers.
Integration checks exercise actual CLI runs, two domains, failure
cleanup, foreground/detached shutdown and MP4/MCAP recording. Skipped checks are
not validation evidence. See [ABC](abc.md), [LIBERO](libero.md), [RoboTwin](robotwin.md),
[RoboDojo](robodojo.md), [RoboCasa](robocasa.md), [BEHAVIOR](behavior.md), [HandsOn](handson.md), [RoboLab](robolab.md) and [BiDex-100](bidex.md)
for device maps.

## Releases

`VERSION` is the only place the version is written; `pyproject.toml` reads it. To release, change
it, commit, and push the tag `v<VERSION>`: the release workflow checks the tag against the file,
runs the unit tests and publishes the GitHub release.

```bash
echo 1.2.0 > VERSION
git commit -am "Release v1.2.0" && git tag v1.2.0 && git push origin main v1.2.0
```
