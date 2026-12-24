# Adding a simulator

This is the procedure for bringing an upstream simulator into Kinex-Sim, from its pinned source to its
tests and docs. Every integration under `simulators/` follows it:

- `simulators/bidex` is a compact in-process example;
- `simulators/robodojo` runs its backend in a native worker;
- `simulators/libero` declares a configuration.

The contracts these steps rely on are in [Design and usage](README.md) and [Devices](devices.md).

## Principles

- **Upstream's behaviour, unchanged.** Run upstream's own environment, controllers, physics and
  evaluator. Change them only through a patch in `patches/<sim>/`, and only when the host or the
  device contract needs it. Document every departure on the simulator's page.
- **Native units and names.** Devices keep upstream's joint names, control units and command
  semantics: a normalized gripper stays normalized. Device types are Kinex's: `joint`, `gripper`,
  `locomotion`, `rgb` and `rgbd`.
- **Judge as upstream's evaluator judges.** Success, reward, step limit, early termination and
  episode selection follow upstream's evaluation script, not its environment's defaults (see
  [Scoring parity](#scoring-parity)).
- **No surprise downloads.** Preparation downloads and verifies assets once.
  `KINEX_SIM_ASSET_SEED` adopts an existing verified depot instead, and launch never downloads.
  Check free disk space before large installs.

## 1. Source

The manifest pins the source, and preparation clones it into `third_party/<sim>`. It then exports
the pinned tree into `.runtime/<sim>` and applies the patches listed in `patches/<sim>/series`, in
order. Pin submodules as `[[nested_sources]]`, each with its own path, URL, commit and editable
`install` directories.

```toml
name = "mysim"
source = "third_party/mysim"
source_url = "https://github.com/org/mysim.git"
source_revision = "<full commit>"
patches = "patches/mysim"
```

Keep each patch minimal and explain it at its top. A change to the source or a patch means removing
`.runtime/<sim>` before preparing again (see [Sources, caches and extension](README.md#sources-caches-and-extension)).

## 2. Environment

1. **Feature:** add a Pixi feature `<sim>` with the dependencies upstream pins (its requirements or
   lock file), and an environment of the same name. Put the environment in the `jazzy` solve group
   when it only runs the world node, beside a native environment (4).
2. **Tasks:** give the feature the three tasks every simulator has:
   - `build = "python -m kinex_sim.provisioning.workspace --simulator <sim>"`;
   - `test-ros`, which sources `.workspaces/<sim>/install` and runs `simulators/<sim>/tests/ros`;
   - `smoke`, which runs `simulators/<sim>/tests/native`.
3. **Unit tests:** put them in `simulators/<sim>/tests/unit`, which pytest collects by default.
4. **Different Python:** when upstream needs a Python that ROS Jazzy lacks, as Isaac Sim's 3.11 does:
   - add a native environment `<sim>-native` with `no-default-feature = true`;
   - name it in the manifest as `native_environment`, with `native_backend = "module:Class"`;
   - register a `WorkerBackend` subclass as the backend (`simulators/robodojo/robodojo_adapter/worker.py`).

   The world node stays in the ROS environment, and the worker runs the native class on its own main
   thread.
5. **Rebuilds:** editing `pixi.toml` or `ros2/kinex_sim_runtime` marks every simulator's ROS build
   stale. Run `kinex-sim doctor <sim>` for each, then `kinex-sim prepare <sim>`; nothing downloads.
   Prepare refuses environments in use by live runs.

## 3. Package

```
simulators/<sim>/
  simulator.toml               the manifest (step 4)
  tasks.toml                   the task catalog (step 5)
  package.xml, setup.py, setup.cfg, resource/<sim>_adapter
  rigs/<rig>/                  workspace.yaml, device profiles and URDFs
  <sim>_adapter/
    configurations/
      basic/configuration.py   standard devices
      <name>/
        configuration.py       device selection and operations
        profiles.yaml          optional generated patch
        workspace/             optional lib/, programs/ and skills/
    backend.py                 the SimulatorBackend (step 9)
    assets.py                  prepare(runtime, task) and check_task(runtime, task) (step 7)
    demos/control.py           the control demo
  tests/unit/  tests/native/  tests/ros/
```

Use a package name distinct from upstream's imports. For example, RoboDojo uses `robodojo_adapter`
for both Python and ROS. Keep `ros_package`, the resource marker, the installation paths and entry
points in sync. An ament_python package declares two entry points in `setup.py`.

- `"kinex_sim.backends": ["<sim> = <sim>_adapter.backend:Class"]`, or the worker class;
- `"console_scripts": ["control_demo = <sim>_adapter.demos.control:main"]`, the finite ROS-only exercise
  that `kinex-sim demo <sim>` runs.

## 4. Manifest

| Key | Meaning |
|---|---|
| `default_task`, `task_catalog`, `python_path` | the task `<sim>` alone selects, the catalog file, and the package directory |
| `task_selector = "catalog"` | when tasks share a native name (RoboTwin Clean and Hard), `load` takes the catalog ID without `<sim>/` and asset hooks receive the resolved catalog entry |
| `environment`, `ros_package` | the Pixi environment of the world node and the ROS package that holds the backend |
| `install` | the generated tree's directories installed editable without dependencies (default `["."]`; `[]` imports it in place) |
| `asset_preparer`, `asset_checker` | `module:function` hooks (step 7) |
| `native_environment`, `native_backend` | a native worker (step 2) |
| `[devices]` | the backend's device inventory by kind (step 8) |
| `scene_options` | upstream's episode controls besides the seed, which launch takes as flags and passes to `load` (step 6) |
| `workspace` | a setup hook for profile changes by task and seed ([HandsOn](handson.md), [BiDex-100](bidex.md)); it runs in the CLI's interpreter, which has PyYAML, NumPy and SciPy (`kinex-sim[cli]`) |
| `[configurations.NAME]` | alternative device sets that `--config` selects ([Devices](devices.md#robot-catalog-and-workspace-setup)); `default` is reserved for the standard devices |

## 5. Task catalog

`tasks.toml` lists `[[tasks]]` entries with:

- `id = "<sim>/<slug>"`;
- `native_task`, upstream's name;
- `robot`, the catalog rig;
- any fields the backend reads, such as a suite or configuration name.

Catalog every task upstream evaluates. An optional `seed` sets a task's default launch seed. Prefer
none: when upstream defines the episodes its evaluation runs, the backend maps seeds onto them
instead (see [Scoring parity](#scoring-parity)).

## 6. Episode selection and randomization

Each simulator chooses and randomizes its episodes in its own terms. Find how upstream's evaluation
controls them, and expose exactly those controls, under upstream's names, values, defaults and
semantics. The controls may be a seed, a scene split, a layout, instance or trial index, a
randomization switch, or anything else. Don't rename them, merge them or invent controls of Kinex-Sim's
own: whatever upstream leaves to chance stays upstream's chance.

- **Seed.** When upstream takes a seed, `--seed` passes it to `load(task, seed)`, and the
  backend seeds through upstream's own seeding. When upstream's evaluation defines which episodes it
  runs, seed k selects its k-th (see [Scoring parity](#scoring-parity)).
- **Other controls.** Each control upstream takes besides a seed is a scene option:
  1. Declare it in the manifest's `scene_options`.
  2. Add it as a keyword-only argument of the backend's `load`, defaulting to upstream's default.
  3. Add a launch flag for it to `SCENE_FLAGS` and the `launch`/`demo` parser in
     `src/kinex_sim/cli/main.py`, with help that names the simulator and upstream's meaning.

  Launch refuses options a simulator does not declare, and the backend checks their values.
- **Tests.**
  - A native test builds upstream's own environment with the same controls and compares the
    episode it builds with the backend's.
  - `tests/unit/test_backend.py` checks that `scene_options` equals the backend's `load` keywords.

## 7. Assets

- **Preparer:** `prepare(runtime, task)` fetches each pinned archive into the shared `AssetStore`
  (`kinex_sim.assets`), verifies it against its pin, and links it into `.runtime/<sim>`.
  If tasks share packs, the same module can also define `prepare_batch(runtime)`.
  It returns a function that registers and checks one task, mounting each pack once per batch.
  With `task_selector = "catalog"`, asset hooks take the resolved task entry with its variant settings.
  The CLI uses it only for multi-task preparation, under the simulator lock. See RoboTwin.
- **Checker:** `check_task(runtime, task)` raises before an environment is built when something
  is missing. It never downloads.
- **Seeding:** where a verified copy already exists on the store's filesystem, adopt it with
  `KINEX_SIM_ASSET_SEED` rather than downloading again.

## 8. Devices

Devices follow Kinex's device contract: its device types, operation names and types, and profile
schema. Kinex-Sim serves them unchanged (see [Devices](devices.md) and [Kinex](kinex.md)). Map
upstream's robot and cameras onto that contract.

- **One inventory.** The backend's `devices`, the manifest's `[devices]` table and every catalog rig
  of the simulator must list the same devices. The export test compares the manifest with the rigs; compare
  the backend's `devices` with the manifest in a native test.
- **New types.** A device type the contract lacks needs that contract, and its endpoints in the world
  node (`ros2/kinex_sim_runtime`), before a simulator uses it.
- **Several options.** Where upstream offers more than one way to expose a device, ask the user which
  one is the default before building it. Examples are a joint or an end-effector controller, or RGB or
  RGB-D cameras. Offer the others as configurations, which `--config` selects
  ([Devices](devices.md#robot-catalog-and-workspace-setup)).

## 9. Backend

Implement `SimulatorBackend` (`src/kinex_sim/core/backend.py`) in a subclass of `Backend`, which holds the
default of everything optional; a MuJoCo backend subclasses `MujocoBackend`
(`src/kinex_sim/core/mujoco_rendering.py`), which also serves its spectators. The world node creates the ROS
endpoints for each device. Choose the operations the configuration needs.

| Operation | What the backend supplies | Example |
|---|---|---|
| Topic | The device inventory, command groups and observation methods determine the standard inputs and outputs. | A joint target and measured joint state |
| Service | The world supplies standard services such as `stop`. For a custom Json request, list `(device, name)` in `services` and answer `call(operation, request)` without stepping. | RoboDojo HexaShell's `left_arm/plan` |
| Action | Declare `actions` and implement [goal execution](#actions). Omit both for a simulator with no actions. | RoboDojo's `left_arm/move` |

For a simulator with several device sets, see [RoboDojo's configuration layout](robodojo.md#configuration-layout).
Each `configurations/<name>/configuration.py` selects devices and an optional episode controller.
Reuse a standard device when its operations are unchanged. Keep custom handlers and their operation
declarations together, as in [HexaShell's gripper](../simulators/robodojo/robodojo_adapter/configurations/hexashell/gripper.py).
The registry and manifest list the same names. The backend and rig builder read the same device
declarations, so adding an action requires no second list of action names in the backend.

`ActionLayout` describes the native control vector for every backend, including those with no ROS actions.

- **Action layout.** `layout` is an `ActionLayout` of `CommandGroup`s.
  - Joint and gripper groups command positions in feedback units, so a measured state is a valid
    hold target.
  - A velocity group is a mobile base.
  - A pose group names the tip link of a joint device. Its targets arrive in `step(action, poses)`,
    and `tip_pose(group)` measures them.
  - A joint group with a tip and `joint_targets` reports its tip's pose, `tip_pose(group)`.
  - A simulator that needs samples within a frame can implement `step_commands(commands)`.
    RoboTwin samples both ends of each frame to drive its arms with the trajectory's velocity.
  - A group with `targets=False` serves no target topic: only the backend's [actions](#actions)
    command it.
  - A joint group with `keep_target` stops at its applied target, as a gripper does, not at its
    measured positions: a hand, whose measured posture on an object would loosen its grasp. Give
    its rig device `rigs.joint(..., keep_target=True)` so the profile's stop says so.
- **Devices.** `devices` comes from `device_inventory(layout, cameras, depth=...)`. Each camera
  provides:
  - `intrinsics(camera)` (width, height, fx, fy, cx, cy in ROS pixel centres);
  - `render(camera)`;
  - `render_depth(camera)` for RGB-D, as float32 metres along the optical axis.
- **Episode.** `load(task, seed, **scene)` loads the instance's one episode, and each `step` advances
  exactly one `period`. Another episode is another instance.
  - The seed fully determines the episode.
  - A load that fails is a failed launch: its caller closes the backend.
  - Native state is touched only on the owner thread.
- **Task description.** After the load, `description` holds the instructions upstream's evaluator
  gives its policy for this episode: `{"instruction": ...}`, read from upstream as its evaluation
  reads it, plus any further text it gives under its own name (RoboDojo's `detailed_instruction`).
  The world node logs it and `kinex-sim describe` reads it back
  ([Task description](devices.md#task-description)); the backend neither prints nor writes it.
- **Ending.** `done` at the step limit it was created with, if any; `success` and `reward` every step.
- **Initialization.** Optionally `initialization`: what `load` resolved from the task, seed and scene,
  such as a layout or a native seed, which `kinex-sim describe` states.
  - Created with `early_stop`, the backend ends where upstream's evaluator ends an episode, and names
    that end in `stop`.
  - `measures()` adds the backend's own fields to the episode record, such as a native seed or a
    graded score.
  - `finalizes = True` with `finalize()`: the native evaluator's final check of the state a stopped
    episode is left in, as upstream makes it at the step limit; the world calls it on every stop
    before the episode ended.
- **Optional.**
  - spectators: `SPECTATORS` names the views, `load` opens those selected in `spectators`, and
    `render_spectators` and `spectator_intrinsics` serve them. One call returns a frame of every view, so
    a renderer that draws all its views in one pass renders once;
  - `camera_rate_hz`;
  - `distortion` for lensed cameras;
  - `configuration=NAME` for declared configurations.

### Actions

A command that runs over several steps and ends by itself, such as RoboDojo's `move`, is a ROS action
the backend defines and executes. The world serves each action the backend lists, carries feedback
and results, and ends its wait when a goal ends. The [action executor](../src/kinex_sim/core/actions.py)
manages the active goals and reports on the native thread.

Keep the control policy separate from this lifecycle. RoboCasa uses
[`kinex_sim.manipulation`](../src/kinex_sim/manipulation.py) for its `handcrafted` configuration.
RoboDojo's [HexaShell controller](../simulators/robodojo/robodojo_adapter/configurations/hexashell/controller.py)
implements `ActionExecutor` directly and plans moves with its own inverse kinematics.

- **Declare.** `actions` lists an `Action(device, name, type)` per operation; the world serves it as
  `<device>/<name>`, of any installed action type. `custom_interfaces/action/Json` is the free-form one:
  its goal, feedback and result cross as the JSON objects they carry, a result's `message` as the
  action's own. Describe the fields and the conditions for success in the operation's profile.
  The runtime uses the status from `finished` to end the ROS goal. Include measurements in
  the result even on failure and explain the failure in `message`.
- **Execute.** Use the `ActionBackend` mixin and set `self.executor` to a fresh `ActionExecutor` subclass
  instance in `load`. In `step`, call `self.executor.apply(action, poses)` on writable targets before
  physics (omit `poses` for a backend without pose groups), then `self.executor.stepped()` after
  measurements update. Guard both calls if some configurations leave `executor` unset.
- **Control.** Implement `prepare(operation, goal)` to return the goal's private state. Raise `Refused`
  for invalid input, which ends the goal without claiming a group. Implement `advance(operation, state)`
  to return `running(commands, feedback)` or `finished(success, commands, result)`. It runs once at
  admission without advancing time, then once per step. Commands map group names to their next
  targets or final holds. Feedback and result are dicts of message fields. If two operations mutate
  the same controller, call `self.replace_group(group)` after validation in `prepare` so the old
  goal's hold cannot overwrite the new goal's first command.
- **Interrupt.** The world handles replacement by a goal or topic, cancellation, stop and episode
  end. Override `interrupt(operation, state, reason)` to return a custom terminal report. By default
  a Json action leaves its last commands in place and reports the reason. For other ROS types,
  supply Result fields in `interrupt` and `Refused(message, result=...)`.
- **Native worker.** The mixin supplies `start`, `end` and `goals`. Private state stays in the native
  interpreter. Only declarations and reports cross to the world.
- **Commanded only by goals.** Set `targets=False` to suppress a group's target topic. Otherwise
  either a target or a goal can take the group from the other.
- **Profile.** `rigs.action(profile, name, type, description)` adds the operation to the device's
  profile; the description is the backend's to write, by the rules of [profile text](devices.md).
- **Tests.** The lifecycle is covered generically (`tests/unit/test_goals.py`, `tests/ros/test_motion.py`,
  on the toy backend's own action). See `TipActions` and `PairPoseToy` in `tests/toy_backend.py`
  for a complete example. Test the executor without a simulator, as
  `simulators/robodojo/tests/unit/test_robodojo_hexa.py` does, and a goal in the graph test.

## Scoring parity

A launch's record should equal what upstream's evaluation would score for the same episode. Read
upstream's evaluation script, not only its environment, and match each item:

1. **Success.** Use the predicate the evaluator counts, read at the same point.
   - LIBERO's success is `env.step`'s `done`, before Kinex-Sim's extra `sim.forward()`.
   - RoboCasa's gym wrapper evaluates `_check_success()` a second time after the step's state update.
   - A predicate with side effects, such as a timer counted per call, must be called as often as
     upstream calls it.
2. **Score.** Report upstream's per-episode score as the reward. For example, RoboDojo scores a
   success 1 and grades only failures.
3. **Step limit.** Record the evaluator's horizon as each task's `max_steps` in the catalog, with
   the off-by-one included: BEHAVIOR's `Timeout` ends on the step after its limit, so its
   `max_steps` is the Timeout plus one. A stepped launch gives the backend that limit; the backend
   takes `max_steps` as given and never falls back to its own, so without one (realtime) no limit,
   upstream's own time limits included, ends the episode. A native test checks the catalog against
   the horizon upstream computes.
4. **Early termination.** `--early-stop` ends where the evaluator ends: at its success, and at the
   task failures it reports.
5. **Episode selection.** Seed k is the episode upstream's evaluation runs as its k-th:
   - LIBERO: initial state k;
   - ABC: world k's seed;
   - BEHAVIOR: test instance k;
   - HandsOn: candidate k of its `handson-eval-v1` protocol. A candidate its settle gate rejects
     fails the launch as `ResetRejected`, and the caller skips it, as upstream's suite does;
   - RoboTwin: the k-th seed its expert check accepts. When that needs a screen, write a tool and a
     committed table: `tools/robotwin_seeds.py`.
6. **Start.** Run the evaluator's own settle and initialization steps, with its seeding.

Prove the items with native tests that drive an independent upstream environment the same way and
compare state, reward and success. Document whatever stays different on the simulator's page.

## 10. Catalog rig

`tools/robots/build_<sim>.py` measures the rig from the live simulator. It writes
`simulators/<sim>/rigs/<rig>/` through `tools/robots/rigs.py`. Include the following files.

- `workspace.yaml`;
- each device's `profile.yaml`, built with `rigs.joint`, `rigs.gripper`, `rigs.camera`, `rigs.world` and,
  for a backend's actions, `rigs.action`;
- kinematic URDFs.

Rigs can share measured files through relative symlinks, as LIBERO's do. Put each device
set under the adapter's `configurations/NAME/`. Use `basic/` for the default, including
simulators with a single device set. Without a `configurations.basic` entry, the catalog resolves
`--config basic` to the unnamed default so the backend needs no configuration argument.
`write_rig(..., adapter=package_directory, configurations=...)` writes the optional
`profiles.yaml` for each named configuration. A shared patch must work on every rig.
Edit the device declarations or builder and regenerate the profiles.

Keep shipped client files in `configurations/NAME/workspace/{lib,programs,skills}/`.
For state that depends on the selected task or seed, implement the manifest's `workspace`
hook, as in [HandsOn](../simulators/handson/handson_adapter/configurations/basic/workspace.py)
and [BiDex](../simulators/bidex/bidex_adapter/configurations/basic/workspace.py). It receives
`(runtime, native_task, seed, profiles)` after the configuration patch and returns changes
by device. Avoid importing the native simulator during setup. Test distinct seeds and verify
that exporting one episode cannot affect the next.

Templates describe standard operations. Device declarations supply the device description and the
text of any custom operations. Keep to the rules of [Devices](devices.md): fields before prose,
no word of the simulator, upstream or the execution mode, and nothing an agent cannot use.

## 11. Tests

- **Unit.** Add `simulators/<sim>/tests/unit` for catalog and manifest checks. The rig export test
  (`tests/unit/test_robot_catalog.py`) and Kinex's schema and readiness test (`tests/kinex/unit`)
  cover every rig, in every declared configuration, automatically.
- **Native.**
  - Parity with upstream: actions, timing and the scoring items above.
  - Every task loads, describes itself (`description["instruction"]`) and steps. Guard a slow sweep
    with `KINEX_SIM_ALL_TASKS=1`.
  - Rendering and spectator isolation.
- **ROS.** A graph test through `tests.ros.support.Graph(backend="<sim>")`: device endpoints, waits,
  stops and cameras.
- **Geometry.** `tests/kinex/native/test_<sim>.py`: the exported rig's FK, mounts and camera frames
  against the simulator.
- **Demo.** `kinex-sim demo <sim>`.

## 12. Docs

- **Page:** add `docs/<sim>.md`, covering:
  - source, environment and assets;
  - devices;
  - timing and episodes, including the scoring parity and any departures, and where the
    instruction comes from;
  - recording and checks.
- **Links:** link the page from `README.md` and `docs/README.md`.
- **Lists:** add the rig to the table in `docs/devices.md`, and the commands to
  [Verification](README.md#verification).
- **Known issues:** when upstream defects are documented rather than fixed, keep them on a known-issues
  page, as BEHAVIOR and HandsOn do.
