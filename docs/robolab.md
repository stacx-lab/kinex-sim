# RoboLab

[RoboLab](https://github.com/NVLabs/RoboLab/tree/364f1b8888b6e15f45a87bc918f815cc5ac845ab)
runs one DROID tabletop episode per world. The catalog covers the 120 tasks in
`robolab/tasks/benchmark`. The default is `robolab/banana-in-bowl`.

## Setup

Install Git LFS and enable it for the account that runs `prepare`. Use a Linux x86-64
host with glibc 2.35 or newer, an Isaac Sim 5.1 compatible NVIDIA RTX GPU, CUDA and Vulkan
driver access, and `libGLU.so.1`. Running this simulator accepts NVIDIA's Isaac Sim license
agreement. The worker sets `OMNI_KIT_ACCEPT_EULA=YES` by default.

```bash
kinex-sim prepare robolab
kinex-sim doctor robolab
kinex-sim tasks list --simulator robolab
kinex-sim launch robolab/banana-in-bowl --config basic --execution-mode stepped --early-stop --timeout 600
```

For absolute flange poses, start a separate world with the other configuration.

```bash
kinex-sim launch robolab/banana-in-bowl --config abs_ik --execution-mode stepped --early-stop --timeout 600
```

The `robolab` Pixi environment provides ROS 2 Jazzy. The `robolab-native` worker runs
Python 3.11, Isaac Sim 5.1 and [Isaac Lab v2.3.2](https://github.com/isaac-sim/IsaacLab/tree/37ddf626871758333d6ed89cf64ad702aef127d0)
using RoboLab's `isaac51` option. Select one GPU with `CUDA_VISIBLE_DEVICES`. Kit matches
the renderer to that CUDA device by UUID. The first launch can take several minutes
while Kit builds its shader cache. See [Isaac Sim startup](README.md#isaac-sim-51-startup).

RoboLab's pinned Git LFS checkout supplies the USD scenes, objects, fixtures, robot,
backgrounds and materials. Even a single-task preparation fetches this shared tree.
Preparation also caches NVIDIA's rubber material and three textures for DROID. The two
scenes with external KLT crate payloads fetch the crate USDs and textures on demand.
Those downloads are SHA-256 checked.

- [The first patch](../patches/robolab/0000-expanded-scenes.patch) keeps the generated
  tree's expanded USDA files as text so Git can apply the scene patch.
- [The second patch](../patches/robolab/0001-local-crate.patch) redirects the payloads
  in `bananas_5_in_crate.usda` and `bottles_crate.usda` to the local crate files.
- The worker resolves remote shader and texture references in the table, grey bin and
  DROID USD layers to their local files in memory. The shared assets stay unchanged.

## Devices

Both configurations export the [DROID rig](../simulators/robolab/rigs/robolab-droid).
Choose the control interface at launch. Both publish measured joints on
`/arm/joint_state` and accept `/arm/stop`.

| Configuration | Arm target | Convention |
|---|---|---|
| `basic` (default) | `/arm/joint_target` | Absolute `panda_joint1` through `panda_joint7` positions in radians as a `JointTrajectory` |
| `abs_ik` | `/arm/pose_target` | Absolute `flange` poses in `arm/base` as a `MultiDOFJointTrajectory`, tracked by RoboLab's differential IK |

The IK target is the Robotiq mount (`base_link` in the USD). Read the current pose from
`/arm/pose_state`. ROS uses XYZW quaternions and the worker sends WXYZ to DROID.
Use small increments and measure tracking error. The fingers extend beyond the flange.

`/gripper/target` takes a scalar in [0, 1]. Values above 0.5 close the jaws and all others
open them. `/gripper/joint_state` reports `finger_joint` as normalized closure and its
rate, scaled by the physical drive range of π/4 radians.

Both configurations select RoboLab's `WRIST_LEFT_RIGHT` preset. The two over-shoulder
cameras and the wrist camera publish 1280×720 RGB images on `/left_camera/image`,
`/right_camera/image` and `/wrist_camera/image`. The rig builder reads the USD joints,
camera mounts and live camera intrinsics. See [devices](devices.md) for the ROS contract.

## Episode variants

DROID runs eight 120 Hz physics steps per action, giving 15 actions per simulated second.
A stepped world uses the task's evaluation horizon, e.g. 750 steps for `banana-in-bowl`.
Realtime disables the evaluation timeout. The worker uses RoboLab's two initial resets
and arms its recorder before the first command.

All 120 tasks accept the same scene options in `launch` and `demo` for either
configuration. For example, reuse one set of arguments across two tasks in Bash.

```bash
variant=(--seed 7 --run-index-offset 5 --instruction-type specific
         --init-pose-noise 0.05 30 --table-material Bamboo --lighting-selection window_warm)
kinex-sim demo robolab/banana-in-bowl --config basic "${variant[@]}" --timeout 600
kinex-sim demo robolab/bowl-stacking-left-on-right --config abs_ik "${variant[@]}" --timeout 600
```

| Option | Effect |
|---|---|
| `--seed N` | Native environment seed |
| `--run-index-offset N` | Episode index for a single environment, initially 0 |
| `--instruction-type FIELD [FIELD ...]` | Select instruction fields, e.g. `vague` or `default specific`. Omit to expose all fields |
| `--init-pose-noise X [YAW_DEG]` | Enable upstream object randomization with translation in metres and optional yaw in degrees |
| `--init-pose-objects NAME [NAME ...]` | Restrict randomization to these objects |
| `--init-pose-workspace X_MIN X_MAX Y_MIN Y_MAX` | Constrain randomization to this workspace in metres |
| `--randomize-background` | Choose one of the 13 non-default HDR/EXR backgrounds when registering the task |
| `--background-seed N` | Seed for `--randomize-background`, independent of `--seed`. Set it for repeatable sampling |
| `--background FILE` | Fix a bundled filename such as `empty_warehouse.hdr`. Excludes random background sampling |
| `--lighting-selection NAME` | Select a complete rig with its own background and intensities |
| `--lighting-intensity VALUE` | Use only the HDR dome at this intensity, optionally with a fixed or randomized background |
| `--table-material NAME` | Bind `Oak`, `Walnut_Planks`, `Bamboo` or `Black_Matte` to the tabletop |
| `--camera-pose-variation NAME` | Apply the upstream `external` (left shoulder), `wrist` or `both` camera experiment |
| `--renderer NAME` | RTX `realtime` (default) or `pathtracing` |
| `--rendering-type NAME` | Realtime quality preset of `performance`, `balanced` or `quality` |

Each task has `default`, `vague` and `specific` instructions. The primary instruction
is `default` when selected, otherwise the first selected field. The description
includes the other selected fields under their original names.

### Object layouts

Omit `--init-pose-noise` for the authored layout. With it, RoboLab samples a layout
from the task name, seed and run index. Change `--run-index-offset` to sample a new
episode. Each group moves up to ±X metres on each tabletop axis. Yaw defaults to
±180° × min(1, X / 0.3). Use `--init-pose-noise 0.05 0` to disable rotation.

`--init-pose-objects` and `--init-pose-workspace` require noise. Omit both to let each
task use all eligible objects and the table bounds. Object names are scene-specific.
For example, add `--init-pose-objects banana --init-pose-workspace 0.2 0.85 -0.38 0.38`
to the first demo to keep the bowl fixed. RoboLab links touching and task-grouped
objects, including the two bowls in the second demo. A fixed or excluded member holds
its whole group in place. Tight layouts can reduce the sampled motion. See the
[upstream layout rules](https://github.com/NVLabs/RoboLab/blob/364f1b8888b6e15f45a87bc918f815cc5ac845ab/docs/init_pose_randomization.md)
and the run's `robolab/init_pose_groups.json` for the groups and fixed-object reasons.

### Appearance and calibration

The nine lighting selections are `sphere_default`, `ceiling_soft`, `ceiling_cool`,
`window_neutral`, `window_warm`, `dark`, `harsh_shadows`, `spotlight` and `soft_shadows`.
The earlier DROID sweep also supports `Directional`, `RedLight`, `GreenLight` and
`BlueLight`. A selection excludes other background and intensity options. For a
background-only sweep, see `assets/backgrounds/backgrounds.json` in RoboLab and use
`--background FILE --lighting-intensity 500`.

Camera variation uses RoboLab's reset sampler. The adapter synchronizes the final
draw to USD so Isaac Lab 2.3.2's tiled renderer keeps the sampled mounts. For these
episodes the worker clears the warmup reset from the recorder and refreshes the
camera poses. RoboLab's HDF5 reader takes its initial extrinsics from row zero.

A normal `setup` exports nominal calibration. For varied cameras run `setup` against
the live world using the same domain, task, seed, configuration and camera variation.

```bash
kinex-sim launch robolab --config abs_ik --seed 7 --camera-pose-variation both --execution-mode stepped --detach --domain-id 27 --timeout 600
kinex-sim setup robolab --config abs_ik --seed 7 --camera-pose-variation both --domain-id 27
kinex-sim describe --domain-id 27 --json
```

`describe` reports the requested options under `episode.scene` and the resolved
background, pose noise scale, yaw range, workspace and sampled camera mounts when
applicable under `episode.initialization`.

## Judging

The worker reads `RobolabEnv.get_env_results()` after each action. This respects the
upstream rejection of physics artifacts in the first two steps. A success scores 1,
as in RoboLab's aggregate results. Otherwise the reward is the recorder's current
subtask score, falling back to zero when absent. `robolab_step` records the accepted
termination step. With `--early-stop`, success or a task failure ends the world.
Without it, the worker retains the first verdict and releases RoboLab's frozen action
mask so the client can keep controlling the robot.

## Recording and checks

`--record DIR` supports the spectator views `viewport` (the mirrored camera), `left`,
`right` and `wrist`. Resizing these observations leaves physics and the policy cameras
unchanged. Use `--record-size 1280x720` for a 16:9 recording. RoboLab also writes its
own episode data under the run's `robolab/` directory.

```bash
kinex-sim demo robolab --config basic --timeout 600
kinex-sim demo robolab --config abs_ik --timeout 600
pixi run --frozen -e robolab-native smoke
pixi run --frozen -e robolab test-ros
```

The native checks compare seeded object poses, background and control traces with
a separate upstream rollout for each configuration.
Set `KINEX_SIM_ALL_TASKS=1` for a much longer load-and-step sweep of all tasks.
The ROS checks exercise both command interfaces, the gripper, stopping, waits and RGB.
