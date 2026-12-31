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

## Episodes and judging

DROID runs eight 120 Hz physics steps per action, giving 15 actions per simulated second.
A stepped world uses the task's evaluation horizon, e.g. 750 steps for `banana-in-bowl`.
Realtime disables the evaluation timeout. The worker uses RoboLab's two initial resets
and arms its recorder before the first command.

| Launch option | Effect |
|---|---|
| `--seed N` | Native environment seed |
| `--run-index-offset N` | Episode index for a single environment, initially 0 |
| `--instruction-type FIELD [FIELD ...]` | Select instruction fields, e.g. `vague` or `default specific`. Omit to expose all fields |
| `--init-pose-noise X [YAW_DEG]` | Enable upstream object randomization with translation in metres and optional yaw in degrees |
| `--init-pose-objects NAME [NAME ...]` | Restrict randomization to these objects |
| `--init-pose-workspace X_MIN X_MAX Y_MIN Y_MAX` | Constrain randomization to this workspace in metres |

The last two options require `--init-pose-noise`. The primary instruction comes from the
task's `default` field when present, otherwise the first selected field. The description
includes the other selected fields under their original names.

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

The native checks replay each configuration's commands in a separate upstream environment.
Set `KINEX_SIM_ALL_TASKS=1` for a much longer load-and-step sweep of all tasks.
The ROS checks exercise both command interfaces, the gripper, stopping, waits and RGB.
