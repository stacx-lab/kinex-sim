# Using Kinex-Sim with Kinex

Kinex-Sim does not depend on Kinex: its graphs, profiles and tests stand on their own
(see [Devices and robot catalog](devices.md)). Its device types, operation names and
profile format are Kinex's, so a workspace that `kinex-sim setup` exports is a Kinex
workspace: `.kinex/workspace.yaml`, `.kinex/devices/<name>/profile.yaml` and
`.kinex/kinex.json` with the `ros-jazzy` provider. Setup neither starts Kinex nor prepares
its Python environment. Use the same task, configuration and seed for setup and launch.
The [export order](devices.md#robot-catalog-and-workspace-setup) matters when a task changes a
camera's calibration or disables a device command. Only the selected configuration's client
libraries, programs and skills are copied into the workspace.

Setup validates any existing `.kinex/kinex.json` before exporting files. It builds a new
workspace in a temporary directory and publishes it in one rename. When adding files to an
existing workspace, setup replaces the settings last. If a file operation fails, setup rolls
back the additions so you can fix the cause and retry in the same directory.

```sh
kinex-sim setup libero/libero-spatial-01 --directory ../my-libero-workspace --domain-id 83
kinex-sim launch libero/libero-spatial-01 --execution-mode stepped --domain-id 83
```

Every operation of a profile is an endpoint of Kinex-Sim's world node, so Kinex borrows the
simulator instead of relaying it. What Kinex adds runs in Kinex:

- the links of each joint and gripper device's URDF, which Kinex publishes on TF from
  `joint_state` while the device is loaded;
- the mounts and fixed frames of the profiles' `frames`, such as `gripper/tcp`, which it
  publishes on TF and looks up from its own tf2 history;
- FK and IK from the URDFs, and the rays of undistorted pinhole cameras from their profiles.

## Interface types

The world's `now` is `custom_interfaces/srv/Now`, its `wait` is
`custom_interfaces/srv/Wait`, and a lensed camera's `geometry`,
`unproject` and `project` are `custom_interfaces/srv/Json`.
[RoboDojo HexaShell](robodojo.md#configuration-layout) uses the same service type for each arm's `plan`
and publishes each gripper's `grasped` as `std_msgs/msg/Bool`. A device's goals, such as the `move`,
`grasp` and `release` of RoboDojo's `hexashell` configuration and those of RoboCasa's `hexashell` configuration, are `custom_interfaces/action/Json`. Kinex-Sim and Kinex each build an
identical copy of the package, from `ros2/custom_interfaces` here and from Kinex's own assets
there, so the types are the same on the wire and neither project needs the other to build or
to call them. The camera
operations take and return the JSON of Kinex's camera geometry operations.

The Json action uses the ROS goal status. A ROS client checks `reply.status` from
`get_result_async()` against `GoalStatus.STATUS_SUCCEEDED`. The result carries a
diagnostic `message` and the JSON object in `response`. In Kinex, `await goal` returns
the decoded object on success. After an abort or cancellation it raises `RPCError`
and the program can inspect `goal.status` and `goal.result`.

Version 1.2.3 removes the action result's `success` field. Upgrade both projects together,
run `kinex-sim prepare <simulator>` for each simulator in use and rebuild external ROS
clients. Kinex rebuilds its own interfaces on next use. The Json service keeps `success`.

## Compatibility checks

Every check that needs Kinex is in `tests/kinex`, apart from Kinex-Sim's own tests, which
run without it. They take Kinex Python from
`KINEX_PYTHON=../kinex/packages/core/assets/python` and are skipped without it.

| Directory | Checks | Runs in |
|---|---|---|
| `tests/kinex/unit` | `custom_interfaces` is the same package here and in Kinex; Kinex's profile schema and readiness plan accept every rig; the `kinex.lib.perception` that RoboDojo's `hexashell` and RoboCasa's `handcrafted` configurations ship triangulate, and RoboCasa's locates from depth; the libraries of their `hexashell` configurations send their goals and measure | the default environment, next to a Kinex checkout |
| `tests/kinex/ros` | Kinex's ROS communication and device host on a Kinex-Sim overlay; `workspace.mjs`, an end-to-end program against a launched LIBERO run | a sourced simulator overlay |
| `tests/kinex/native` | `test_<simulator>.py`: the exported rig's FK, mounts and camera frames, through Kinex's kinematics, against the simulator | that simulator's native environment |

```bash
export KINEX_PYTHON=$PWD/../kinex/packages/core/assets/python
pixi run --frozen python -m pytest -q tests/kinex/unit
pixi run --frozen -e abc bash -c \
    'source .workspaces/abc/install/local_setup.bash && python -m pytest -q tests/kinex/ros'
pixi run --frozen -e abc python -m pytest -q tests/kinex/native/test_abc.py
pixi run --frozen -e handson-native env PYTHONPATH=src:simulators/handson:.runtime/handson \
    python -m pytest -q -p no:cacheprovider tests/kinex/native/test_handson.py
```

LIBERO, RoboTwin, RoboCasa and BiDex-100 run as ABC does, and RoboDojo, BEHAVIOR and RoboLab as
HandsOn does, in `robodojo-native`, `behavior-native` and `robolab-native`. The schema and readiness check also
needs Node, a built Kinex core and `KINEX_PYTHON_PROJECT`, one prepared `.kinex/python`
directory, because Kinex provisions a multi-gigabyte environment per workspace.
