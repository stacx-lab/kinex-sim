# HandsOn

HandsOn runs its 66 dexterous-manipulation tasks on two ROKAE AR5 arms with Wuji hands
in Isaac Sim 5.1 and Isaac Lab, as its official PhysX evaluator builds them: Core-50
(`t01`–`t50`) and Transfer-16 (`eval_comb01..06`, `eval_gen01..07`, `eval_flex01..03`).
Upstream is pinned to `879b5344bfbfd432c6b9627c3d0f7249587f0b9c`, with Isaac Lab v2.3.2
(`isaac-sim/IsaacLab@37ddf626`) as a nested source. See the [design and CLI
guide](README.md) for shared lifecycle and timing contracts, and [HandsOn: known
environment issues](handson-known-issues.md) for what is known to be wrong or surprising in
the tasks, and which of it Kinex-Sim corrects.

```bash
kinex-sim prepare handson
kinex-sim tasks list --simulator handson
kinex-sim launch handson/t12-load-and-start-microwave --execution-mode stepped --early-stop --seed 3 --timeout 1800
kinex-sim setup handson/t12-load-and-start-microwave --seed 3 --directory ../my-handson-workspace
```

`handson` selects `t24_place_ball_in_bowl`. Task IDs are the native names with
hyphens, such as `handson/eval-flex02-fold-towel-twice`.

## Native worker, source and assets

The world node runs in the `handson` environment (the shared ROS environment) and proxies
`handson_adapter.backend.HandsOnSim`, which runs on the main thread of a worker in
`handson-native`: Python 3.11, Isaac Sim 5.1, CUDA 12.8 torch 2.7 and Isaac Lab's direct
requirements, the pins `robodojo-native` shares, plus HandsOn's own. As for RoboDojo, the
worker sees one GPU, the first in `CUDA_VISIBLE_DEVICES`, and renders on its Vulkan device.
See [Isaac Sim 5.1 startup](README.md#isaac-sim-51-startup) for the optional RTX workaround on the L40S host.

HandsOn bundles its robot, task and rendering assets in git, so nothing is downloaded:
preparation clones upstream (6.5 GB with history), exports it into `.runtime/handson`
(4.2 GB), installs `handson` and Isaac Lab's `isaaclab` package editable without
dependencies, links three of Isaac Sim's MDL modules beside upstream's archived materials (see
[Upstream corrections](#upstream-corrections)), and checks every task's budget, upstream's
SHA-256 pins of the bundled robot and rendering assets, and those links.

## Upstream corrections

Preparation corrects three upstream defects whose correction leaves the scored task
bit-identical. Every other upstream defect stays as the evaluator has it; [known
issues](handson-known-issues.md) gives the rule, the evidence and the rest.
- **Kit's present thread** (`patches/handson/0001`): Isaac Lab's headless app turns it off under
  the extension's pre-Kit-107 name, `omni.renderer.core`, so every world, idle or not, kept
  presenting about 300 frames a second, each a GPU interrupt; with several worlds per GPU a
  host can lock up. The patch uses `omni.kit.renderer.core`.
- **Materials:** three archived MDL files import Isaac Sim's `OmniGlass_Opacity`,
  `OmniPBR_ClearCoat` and `OmniPBRBase` by relative name, which MDL resolves only beside the
  importing file, so glass and some plastics in `t15`, `t27`, `t29`, `t30` and `t37` rendered
  opaque red. Preparation links the three modules there from the pinned Isaac Sim, and the
  asset check requires the links; nothing NVIDIA ships is copied into the repository.
- **`eval_gen06_spray_shoe`'s spray cone** (`patches/handson/0002`): setup hid the cone and its
  same-named child mesh, but showing a spray un-hides only the cone, so no spray was ever
  visible. The patch hides only the prim the spray toggles.

## Episodes

A launch builds the episode as upstream's `handson/evaluation/native.py:run_episode` does:
- **Seed:** the launch's seed `k` (0, 1, 2, …) is the task's candidate `k` of upstream's
  `handson-eval-v1` protocol and runs at that candidate's public seed (see [Seeds and the
  settle gate](#seeds-and-the-settle-gate)). For 16 Core tasks the public seed selects a
  setting and derives the reset seed.
- **Task contract:** the task's frozen contract replaces every `HANDSON_*` variable.
- **Scene:** construction converts the task's MJCF scene into the run directory (about
  0.5 GB, removed when the run stops).
- **Settle gate:** after the reset, a stable-origin gate settles the scene. A candidate it
  rejects fails the launch, and upstream's protocol skips it.
- **Instruction:** the seeded instruction (canonical or paraphrased). Its `prompt` is the
  [task description](devices.md#task-description)'s `instruction`; the whole binding is
  upstream's `handson/PROMPT.json` receipt in the run's directory (`.cache/kinex-sim/runs/<id>/`).

Booting Isaac, converting the scene and settling take minutes (about 2.5 on an L40S); allow
`--timeout 1800`. A worker serves the one episode it was launched with.

Control runs at 30 Hz: four 1/120 s PhysX substeps per step, eight 1/240 s for
`t37_scrub_bottle`. Each step also records the evaluator's per-substep PhysX ground-truth
trace, which its settle gate and contact checkers read. A step costs hundreds of milliseconds
of wall time (0.4–0.9 s on a shared L40S), so a realtime run is slower than real time; prefer
`stepped`. A stepped run's step limit, the catalog's `max_steps`, is upstream's
evaluation budget (`budgets.json`, three times the 75th percentile of demonstration length;
the `eval_flex` tasks keep their native durations), from 222 steps (`t19`) to 7200
(`eval_flex01`); a realtime run has none.

Success is upstream's `succeed` at each step. The evaluator ends a trial at its first
outcome (`evaluation/rollout.py`), and so does a run launched with `--early-stop`: at a
success, or at a task failure, whose cause the record names:
- `native_failed`, with the native info that explains it, such as
  `native_failed: ycb01_failure_reason=ball_or_hand_touched_gate`: 38 tasks have failure
  predicates, from a dropped object or a forbidden contact to a step order violated or a
  physics check failed;
- `native_c12_direct_hand_contact` for `t11_line_up_blocks`, the evaluator's own rule;
- `native_terminated` when the native environment ends a trial without either flag, as
  `t17_open_latched_door` can.

A step that succeeds and fails at once is a success, as the evaluator scores it. The other
27 tasks can only succeed or time out. Without `--early-stop` the episode runs to its horizon
and reports no failure; `success` is the native `succeed` of its last step, and some states
make it unreachable without failing, even with `--early-stop`: in `t02` a cable seated before
the plug, in `t20` the left hand touching the pen first, in `t31` an interrupted brew, and in
`t45` and `eval_comb06` a lost left-hand contact. Tasks whose success does not latch can also lose a success before the
horizon. `t10_lift_carton` scores support, lift and hold, recording grip force as a
diagnostic, as the evaluator does.

## Seeds and the settle gate

Upstream's evaluation protocol, `handson-eval-v1` (`handson/evaluation/leaderboard.py` and
`suite.py`), fixes the episodes it runs. Every task has one public, ordered list of candidates;
candidate `i` runs at seed `sha256(["handson-eval-v1", "public", task, i])`, which selects the
setting, reset layout, camera jitter, goal and instruction. A task's trials are its first
candidates in that order whose reset succeeds. When the native reset raises
`RecordingOriginStabilityError` before the policy acts, as the settle gate does, the candidate is
skipped and the next one takes its trial; any other error is an error, never a skip. A task
examines at most twice its planned trials. The `zero_shot` track, the one for prompted agents,
plans ten trials per task.

A launch's seed `k` is the task's candidate `k`: it runs at that candidate's public seed, as
upstream's evaluator runs `--seed public_seed(task, k)`. Any seed 0 or above launches; a
`zero_shot` run of ten trials examines at most candidates 0–19. When the settle gate rejects the
reset, the launch fails at once and is not replaced:

```text
WorkerError: native ResetRejected: upstream rejects the reset of t24_place_ball_in_bowl seed 1
(initial_geometry_gate), a candidate its protocol skips; launch seed 2: ...
```

A harness that runs trials as upstream's suite does launches seeds 0, 1, 2, … in order and
skips a launch that fails with `ResetRejected`, and no other, so a task's trials are its first
accepted candidates. Which resets a GPU rejects can differ between machines, which upstream
allows for. The episode record's `seed` is the candidate and `native_seed` its public seed,
which `kinex-sim describe` states under `initialization`.

A seed samples the layout, the table height and, where a task has one, its goal. `t24`
always asks for the tennis ball and `t26` for the apple: only the constructor overrides of
upstream's archived paper trials choose their targets, and Kinex-Sim does not use those
trials. For the 16 tasks in upstream's `settings.json`, the seed selects a setting and
derives the reset seed. The instruction is fixed by task, seed and goal: canonical for
about one seed in five, else one of 32 paraphrases. The task description holds only
`PROMPT.json`'s `prompt`. Its `canonical_prompt` (the unparaphrased instruction), `goal` and
`native_goal_readback` must not reach the agent; `eval_gen05`'s readback also gives the
knobs' initial angles. Every receipt in `<run>/handson/` is the judge's, not the agent's:

| Receipt | Holds |
|---|---|
| `PROMPT.json` | The instruction, its draw and the goal |
| `ORIGIN_PARAMETERS.json`, `ORIGIN_IMPLEMENTATION.json`, `TRACE_IMPLEMENTATION.json`, `CHECKER_LAYOUT_PATCH.json` | The settle gate's parameters and pinned implementations |
| `SETTING_SELECTION.json` (16 tasks) | The setting, such as `t38`'s initial and target knob angles, and every derived seed |
| `TASK_BOUNDARY.json`, `TASK_BOUNDARY_SETTLE.json` (`t01`, `t15`, `t38`) | Every object pose and joint position, and the native task info |
| `CARTON_RAW_FORCE_000/` (`t10`) | Raw grip force |
| `AS019_SCENE_BRIDGE.json` (`t22`) | The scene bridge |

The settle gate is upstream's, per task contract: a frozen stable-origin gate for 34 Core
tasks, a checker-boundary gate for `t01`, `t15` and `t38`, and the current gate with its
defaults for Transfer-16. Thirteen tasks have no settle gate: `t05`, `t12`, `t13`, `t20`, `t21`,
`t30`, `t31`, `t32`, `t37`, `t42`, `t43`, `t45` and `t46`. It rejects a reset that drifts more
than 5 mm or 3° while settling, penetrates, or does not come to rest in time. The checker-boundary
gate fails with an ordinary error, not a rejection, so upstream's protocol does not skip it.
The gate checks only that the scene comes to rest: it accepted `t09_insert_peg` at native seed 0
although its socket tray slid 6 cm while settling ([known issues](handson-known-issues.md)).

*Measured* at the pin on one 8-GPU host, one reset per candidate in a process of its own: of
570 candidates in 56 tasks, the gate rejected 23 (4.0 %), 21 for their initial geometry and 2
for a stability timeout. `t27` rejected 8 of 18, `t23` and `t25` 3 of 13 each, `t07` 2 of 12,
and `t04`, `t14`, `t19`, `t24`, `t26`, `t33` and `eval_comb03` one each; no candidate raised
another error. A reset took 51 s at the median. On that host
`t24`'s candidate 1 is rejected (its scene drifts 7.4 mm while settling), so seed 1 of `t24`
fails to launch there.

Upstream's leaderboard (`docs/leaderboard.md` at the pin) ranks three prompted agents, GPT-6,
GPT-6.2 Astra and Fable 5.2, on a palm-and-finger interface like Kinex-Sim's, except that its
`move_eef` plans the timing of each move, over ten trials per task with a budget of model calls
rather than steps. Their results name ten fixed trials
per task but no seeds, so their episodes need not be the protocol's trials. A submission to the
`zero_shot` track runs the protocol's trials, but through upstream's own evaluator and its
policy transports, not through Kinex-Sim.


## Workspace configurations

The default and `--config basic` use the standard devices without a library.
`--config v14` adds the [RSI HandsOn Core-50 V14 global workspace](../simulators/handson/handson_adapter/configurations/v14/workspace/).
It ships `kinex.lib.bimanual`, `pathcheck`, `sight`, `wuji` and seven skills, including
`playbook`. Task-specific practice files are excluded. The standard profiles, seeded
camera geometry and read-only left devices on held tasks are unchanged. The library
was developed using Core-50 practice episodes and requires arm joint positions and
camera calibration. Use it for experiments outside the official zero-shot protocol.

```sh
kinex-sim setup handson/t24-place-ball-in-bowl --config v14 --seed 0 --directory ../hands-v14
kinex-sim launch handson/t24-place-ball-in-bowl --config v14 --seed 0 --execution-mode stepped --early-stop
```

## Devices

Palm poses, hand joint targets and camera operations are defined in the
[standard configuration](../simulators/handson/handson_adapter/configurations/basic/).
The [rig data](../simulators/handson/rigs/) supplies measured frames, profiles and URDFs for setup.

| Device | Interfaces |
|---|---|
| `world` | `world/now`, `world/wait`, `world/stop`, `/clock`, `world/spectator/*` while recording |
| `right_arm`, `left_arm` | `<arm>/joint_state`, `<arm>/pose_target`, `<arm>/pose_state`, `<arm>/stop` |
| `right_hand`, `left_hand` | `<hand>/joint_state`, `<hand>/joint_target`, `<hand>/stop` |
| `head_camera`, `left_camera`, `right_camera` | `<camera>/image`, `<camera>/camera_info` |

Upstream's leaderboard lets a policy observe the three images, the measured 52-D state (each
palm's position and rotation, each hand's 20 joints) and the instruction
(`leaderboard/README.md`, rule 5), so every `joint_state` carries positions alone, without
velocities or efforts. The arms' seven joint positions are the one state beyond it: Kinex
places the arm links, and on them each palm, hand and wrist camera, from them.

Arms are commanded as upstream's EEF52 actions command them: by the pose of the palm,
`<side>_palm_link`, the arm's tip link `palm`. A `pose_target` is a
`MultiDOFJointTrajectory` of palm poses in `<side>_arm/base` (the arm's `link0_<side>`,
mounted in `world:base`, which is Isaac's world), timed from receipt. Kinex-Sim interpolates
it at 30 Hz, positions linearly and rotations by slerp, and each step hands upstream the
palm's world pose with the hand's targets, unchanged. Everything after that is upstream's:
- **IK:** the task's own arm IK, Isaac Lab's damped least squares (λ 0.04) by default, one
  iteration per step from the measured joints, so a distant pose takes several steps, and
  the redundant elbow is the IK's, not the client's;
- **palm limits and guards** that rewrite the commanded palm before the IK, such as
  `eval_flex02`'s, `t10`'s lift guard, and the tracker-jump rejection and 0.78 m reach of
  `t21` and `eval_comb03`;
- **task mechanisms** that read it, such as the laptop hinge of `t16` and `eval_comb02`,
  whose brake releases only while the commanded right palm rises with the hand on the
  display, and `t41`'s arm-rate bound;
- **joint limits and drives:** the task contract's arm settings and stiff PD drives, which
  hold a free arm but neither compensate a load nor pass through objects.

Upstream keeps frozen copies of its base environment for some Core tasks, each with the arm
IK and control path its results were recorded on: `core_box_base` (`t03`, `t14`,
`t24`–`t26`), `core_pitcher_base` (`t04`, `t19`, `t44`, `t50`), `core_peg_base` (`t09`) and
`core_photograph_base` (`t23`). `t22` wraps the shared IK; the other 54 tasks use it as is.
Every task solves the full palm pose by damped least squares. A pose may be reached only in
part. `pose_state` reports the measured palm pose in
`<side>_arm/base` with `joint_state`'s stamp, the pose TF gives `<side>_arm/palm`. An arm
not yet commanded is upstream's idle: it holds its reset posture. A stop holds the measured
palm. Upstream treats a zero palm pose as no new command, so a commanded arm never returns
to idle.

Single-arm tasks `eval_comb01`, `eval_gen01`, `eval_gen03`, `eval_gen06` and `eval_gen07`
hold the left arm and hand at home and never ask for their targets
(`bimanual_assembly_env.py:_apply_joint_targets`). Their workspaces from `kinex-sim setup`
declare no commands on those two devices, only their state, so a client that goes by the
profiles, as Kinex does, has no command to send. The other single-arm tasks drive both arms upstream: those built on the frozen bases,
which predate the hold, and the five Core tasks upstream exempts from it (`t11`, `t29`,
`t33`, `t34`, `t47`).

Hands are `joint` devices of 20 joints, `<side>_finger1_joint1`..`<side>_finger5_joint4`.
The order is finger-major from the thumb, the order of EEF52's hand20 values. Targets are
absolute joint positions in radians, handed to upstream unchanged at each step; its PhysX path
sets them as the finger drives' targets at once, except in `eval_flex01`, which spreads each step's
change over its substeps. The drives are the task's own ([known issues](handson-known-issues.md),
12.3). A hand's stop keeps the finger targets applied so far (the reset posture
before the first command), as a gripper's keeps its grip under Kinex's grip contract: fingers
stalled on an object sit short of their targets, so holding their measured posture would loosen
the grasp, and Kinex stops every device a failed invocation commanded. The rig
`handson/handson-rokae-wuji`:
- holds the arm chains and hand trees from upstream's robot MJCF;
- ends each arm at `palm` (`<side>_palm_link`), the pose EEF52 and `pose_target` command;
- ends each finger at `<side>_finger<n>_tip`, the hand's `tip_links`: the fingertip centre of
  upstream's task checks (`_wuji_fingertip_positions`), fixed in the distal link 3.13 cm along
  it for the thumb and 2.67 cm for the other fingers, about 2 mm inside the fingertip's end, and
  turned as that link. Kinex's FK and IK take a fingertip by name, `position_only` for a point;
- mounts each hand and wrist camera on its arm's `palm`.

Cameras are RGB and render through upstream's three-view RTX capture: its exposure per
sensor, and wrist views that hide the wrist's own cables. One capture renders all three
views at a camera sample, six path-traced passes each (about 4 s, 14 s on a shared L40S); it
never steps physics. A subscribed camera therefore samples at 2 Hz of simulation time, not
30 Hz. A new subscriber still gets the current frame at once, so a read (subscribe, take
one frame, unsubscribe) renders the current step whenever it reads. The cameras are the
evaluator's for the task and seed:
- **Head camera:** the Gemini 336's calibration (854×480, fx 463.39, fy 463.00, an
  off-center principal point) and lens, OpenCV's Brown-Conrady model (k1, k2, p1, p2, k3).
  Its profile states the lens (`opencv_brown_conrady`) and field of view, and the world node
  serves `head_camera/geometry`, `unproject` and `project` (`custom_interfaces/srv/Json`)
  through that lens; images stay as rendered.
- **Wrist cameras:** undistorted pinholes of 848×480 on the palms (fx 272.14 left, 267.01
  right), or both 269.56 in `t05` and `t15`, whose camera profile is their own.
- **Principal points:** Isaac's lens places upstream's K with pixel corners at integers, so
  each profile states K's principal point less half a pixel, in ROS pixel centers: (431.27,
  239.42) for the head camera, the image center for the wrists.
- **Mounts:** each episode draws an offset per camera from its camera seed (at most 2 mm and
  0.3° per axis), as the evaluator's capture does: the setting's camera seed for the 16 tasks
  with a setting, else the native seed. The head camera is fixed in the world and each wrist
  camera on its palm, both at their nominal mount composed with that offset.

`kinex-sim setup handson/TASK --seed K` exports the workspace of that task and seed: the rig
with each camera's intrinsics and drawn mount, and in the five held tasks the left arm and
hand without commands (`handson_adapter.configurations.basic.workspace`, from upstream's camera contracts
without Isaac; it needs `kinex-sim prepare handson`). The catalog rig itself holds the
default profile at nominal mounts.

## Recording and checks

With `--record`, spectators `third_person`, `left_wrist` and `right_wrist` follow the
head and wrist cameras at 960×720 with their horizontal field of view. Each renders alone,
two path-traced passes per sample (about 3 s), so `--record-views` and `--record-rate` set
much of a recorded run's cost.

```bash
pixi run --frozen -e handson-native smoke                       # native checks via worker processes
KINEX_SIM_ALL_TASKS=1 pixi run --frozen -e handson-native smoke  # every task boots Isaac (hours)
pixi run --frozen -e handson test-ros
kinex-sim demo handson --timeout 1800
pixi run --frozen -e handson-native env PYTHONPATH=src:simulators/handson:.runtime/handson \
    python tools/robots/build_handson.py                # rewrites the catalog rig
```

The native checks drive both palms by pose and check, per task, that the exported workspace
commands exactly the arms upstream drives, and that each camera's image lines up with the
geometry its profile states. `tests/kinex/native/test_handson.py` (with `KINEX_PYTHON`)
compares the exported workspace of `t24` at seed 0 (palm FK, the arm base mounts, the distal
finger links, the fingertips against upstream's own `_wuji_fingertip_positions`, and the drawn
camera mounts) with Isaac.
