# Kinex-Sim

**Public robotics simulators as managed ROS 2 graphs.** Kinex-Sim is the simulator companion of
[Kinex](https://github.com/stacx-lab/kinex), the robotics harness for coding agents. It also works
on its own, with any ROS 2 client.

[![Release](https://img.shields.io/github/v/release/stacx-lab/kinex-sim?label=release)](https://github.com/stacx-lab/kinex-sim/releases)
![ROS 2 Jazzy](https://img.shields.io/badge/ROS%202-Jazzy-blue)
![Linux x86-64](https://img.shields.io/badge/platform-Linux%20x86--64-lightgrey)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)

One command installs a benchmark at a pinned upstream commit, and another launches one of its
tasks as a ROS 2 graph:

- **Standard ROS interfaces.** Arms, grippers, mobile bases and cameras are topics, services and
  actions on a single `world` node. There is no HTTP or WebSocket bridge.
- **Upstream behavior and scoring.** Each simulator runs upstream's own physics, controllers and
  evaluator. Every departure is an explicit patch, documented on the simulator's page.
- **Isolated environments.** Each simulator has its own locked [Pixi](https://pixi.sh)
  environment with ROS 2 Jazzy from RoboStack. No system ROS installation is needed.
- **Stepped or realtime.** A stepped world advances only while a client waits on it, so a slow
  controller or a thinking agent loses no simulation time.
- **Recording and judging.** A run can record spectator videos or rosbags, and upstream's
  evaluator scores its episode.

## Supported simulators

| Simulator | Engine | Robot | Tasks |
| --- | --- | --- | --- |
| [ABC](docs/abc.md) ([upstream](https://github.com/amazon-far/abc)) | MuJoCo | Two YAM arms | 33 |
| [LIBERO](docs/libero.md) ([upstream](https://github.com/Lifelong-Robot-Learning/LIBERO)) | MuJoCo (robosuite) | Franka Panda | 130 |
| [RoboTwin 2.0](docs/robotwin.md) ([upstream](https://github.com/RoboTwin-Platform/RoboTwin)) | SAPIEN | ALOHA AgileX, two arms | 50, each Clean and Hard |
| [RoboTwin 2.0-Plus](docs/robotwin-plus.md) ([upstream](https://github.com/Robot-Robustness/RoboTwin2.0-Plus)) | SAPIEN | ALOHA AgileX, two arms | 50, under eight configurations |
| [RoboDojo](docs/robodojo.md) ([upstream](https://github.com/RoboDojo-Benchmark/RoboDojo)) | Isaac Sim 5.1 | Two ARX X5 arms | 42, and 12 randomized variants |
| [RoboCasa](docs/robocasa.md) ([upstream](https://github.com/robocasa/robocasa)) | MuJoCo (robosuite) | Franka Panda on an Omron mobile base | 365 |
| [BEHAVIOR](docs/behavior.md) ([upstream](https://github.com/StanfordVL/BEHAVIOR-1K)) | Isaac Sim 5.1 (OmniGibson) | R1Pro mobile manipulator | 100 |
| [HandsOn](docs/handson.md) ([upstream](https://github.com/TsinghuaC3I/HandsOn)) | Isaac Sim 5.1 (Isaac Lab) | Two ROKAE AR5 arms with Wuji hands | 66 |
| [BiDex-100](docs/bidex.md) ([upstream](https://github.com/robbyant-research/BiDex-100)) | MuJoCo | Two Franka FR3v2 arms or an Astribot S1, with Sharpa Wave hands | 106, each in and out of domain |

Each page lists the simulator's devices, assets, configurations and known issues.

## Requirements

- Linux x86-64
- [Git](https://git-scm.com), [uv](https://docs.astral.sh/uv/) and [Pixi](https://pixi.sh)
- A graphics driver with EGL support
- For RoboDojo, BEHAVIOR and HandsOn, an NVIDIA GPU that Isaac Sim 5.1 supports

For the optional RTX startup workaround on the L40S host with driver 595.112.07,
see [Isaac Sim 5.1 startup](docs/README.md#isaac-sim-51-startup).

Asset downloads range up to tens of gigabytes per simulator; see each simulator's page before
preparing it.

## Installation

```bash
git clone https://github.com/stacx-lab/kinex-sim.git
cd kinex-sim
bash tools/bootstrap.sh          # creates .venv with the kinex-sim CLI
source .venv/bin/activate
```

Then prepare the simulators you want. Preparation fetches the pinned source, builds the
environment and the ROS packages, and downloads the assets:

```bash
kinex-sim prepare abc                       # every ABC task
kinex-sim prepare abc --task pouring        # or the assets of one task only
kinex-sim doctor abc                        # check readiness without downloading
```

## Quick start

Launch a task, look at its graph and stop it:

```bash
kinex-sim tasks list --simulator abc
kinex-sim launch abc/put-plastic-bottles-in-bin --execution-mode stepped --detach
kinex-sim exec RUN_ID -- ros2 topic list
kinex-sim judge RUN_ID
kinex-sim stop RUN_ID
```

`launch` prints the run ID and its ROS domain. `exec` runs a command in the run's environment and
domain. `status`, `judge` and `stop` can omit the run ID while only one run is live. Without
`--detach`, `launch` stays in the foreground and Ctrl-C stops the run.

### Controlling a run

A controller is an ordinary ROS 2 program. This one closes ABC's left gripper and advances the
stepped world by one second:

```python
# controller.py
import time

import rclpy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64

from kinex_sim.clients import WorldClockClient

rclpy.init()
node = rclpy.create_node("controller")
world = WorldClockClient(node)
grip = node.create_publisher(Float64, "left_gripper/target", 1)
states = []
node.create_subscription(JointState, "left_gripper/joint_state", states.append, 1)
while grip.get_subscription_count() == 0:  # wait for the world to discover the publisher
    time.sleep(0.05)

grip.publish(Float64(data=0.0))            # close the left gripper
reply = world.wait(1.0)                    # advance one second of world time
print(reply.success, reply.message, f"world time {reply.time_s:.2f} s")
print("left gripper:", states[-1].position if states else None)
rclpy.shutdown()
```

```bash
kinex-sim exec RUN_ID -- python controller.py
```

The devices of a run share one interface:

| Device | Main endpoints |
| --- | --- |
| World | `world/now`, `world/wait`, `world/stop`, `/clock` |
| Arm | `<arm>/joint_state`, `<arm>/joint_target`, `<arm>/stop` |
| Gripper | `<gripper>/joint_state`, `<gripper>/target`, `<gripper>/stop` |
| Mobile base | `<base>/velocity`, `<base>/odometry`, `<base>/stop` |
| Camera | `<camera>/image`, `<camera>/camera_info`, and `<camera>/depth` for RGB-D |

Some simulators command arms by pose instead, and several offer alternative device sets through
`--config`, such as `hexashell` on RoboDojo and RoboCasa, which controls arms and grippers via actions, and `goal`
on RoboTwin, actions beside the joint and grip targets. See
[Devices and robot catalog](docs/devices.md#robot-catalog-and-workspace-setup) for how each simulator
combines its measured rigs, device configurations and task-specific calibration during setup.

### Execution modes

- `--execution-mode realtime` (default): the world keeps advancing while the agent thinks, as fast as the simulator runs.
- `--execution-mode stepped`: the world advances only during a `world/wait`. Commands and camera
  reads cost no simulation time. A stepped episode ends at its task's step limit, upstream's
  evaluation horizon where it has one, and with `--early-stop` also where upstream's evaluator
  ends it.

A run is one episode of one task and seed (`--seed`). To start over, stop it and launch another.

### Recording

```bash
kinex-sim launch abc/pouring --execution-mode stepped --detach --record ./recordings/pouring
```

`--record DIR` saves one MP4 per spectator view. `--record-type bag` writes an MCAP rosbag
instead, and `both` writes both. A recording follows simulation time, so pauses of a stepped
world add no footage.

## Using Kinex-Sim with Kinex

`kinex-sim setup` exports a task's devices as a Kinex workspace. Export it and launch the task on
the same ROS domain:

```bash
kinex-sim setup libero/libero-spatial-01 --directory ../workspace_libero --domain-id 83
kinex-sim launch libero/libero-spatial-01 --execution-mode stepped --domain-id 83
```

Then open [Kinex](https://github.com/stacx-lab/kinex) in the exported directory and give it the
task. See [Using Kinex-Sim with Kinex](docs/kinex.md).

## Commands

| Command | Use |
| --- | --- |
| `kinex-sim prepare SIMULATOR` | Install a simulator: source, environment, ROS packages and assets |
| `kinex-sim doctor SIMULATOR` | Check that a simulator is ready, without downloading |
| `kinex-sim tasks list` | List tasks, optionally for one `--simulator` |
| `kinex-sim launch SIMULATOR[/TASK]` | Launch a task as a ROS 2 graph |
| `kinex-sim demo SIMULATOR[/TASK]` | Launch a task and run a short scripted actuation check |
| `kinex-sim status [RUN_ID]` | Show a run's state, ROS domain and log |
| `kinex-sim exec RUN_ID -- COMMAND` | Run a command in a run's environment and ROS domain |
| `kinex-sim describe --domain-id N` | Print the task description of the live run on a domain |
| `kinex-sim judge [RUN_ID]` | Print the evaluator's result for a run's episode |
| `kinex-sim stop [RUN_ID]` | Stop a run and finalize its recording |
| `kinex-sim setup SIMULATOR/TASK` | Export a task's devices as a Kinex workspace |
| `kinex-sim robots list` | List the robot rigs of the catalog |

Every command takes `--help`, and all but `exec` take `--json` for machine-readable output.

## Documentation

- [Design and usage](docs/README.md): lifecycle, timing, interfaces, recording, caches and
  verification
- [Devices and robot catalog](docs/devices.md): the device contract and workspace export
- [Using Kinex-Sim with Kinex](docs/kinex.md)
- [Adding a simulator](docs/adding-a-simulator.md)
- Simulator pages: [ABC](docs/abc.md), [LIBERO](docs/libero.md), [RoboTwin](docs/robotwin.md),
  [RoboTwin 2.0-Plus](docs/robotwin-plus.md),
  [RoboDojo](docs/robodojo.md), [RoboCasa](docs/robocasa.md), [BEHAVIOR](docs/behavior.md),
  [HandsOn](docs/handson.md), [BiDex-100](docs/bidex.md)

## Contributing

Issues and pull requests are welcome. Read [AGENTS.md](AGENTS.md) first, and
[Adding a simulator](docs/adding-a-simulator.md) before porting one. Run the unit tests with:

```bash
pixi run --frozen test
```

[Verification](docs/README.md#verification) lists each simulator's native and ROS checks.

## Acknowledgements

Kinex-Sim runs the work of the ABC, LIBERO, RoboTwin, RoboTwin 2.0-Plus, RoboDojo, RoboCasa,
BEHAVIOR-1K, HandsOn and BiDex-100 teams, on MuJoCo, robosuite, SAPIEN, Isaac Sim and Isaac Lab,
with ROS 2 from [RoboStack](https://robostack.github.io). The goals of the `hexashell`
configurations are ported from [HexaShell](https://github.com/HexaFuture/HexaShell). Thanks to their
authors and maintainers.

## License

Kinex-Sim is licensed under the [Apache License, Version 2.0](LICENSE) and provided "AS IS",
without warranties. Third-party components retain their own licenses; see the
[third-party notices](THIRD_PARTY_NOTICES.txt).

The simulators and their assets are not part of this repository: `kinex-sim prepare` downloads
them from upstream, and each keeps its own license and terms. Preparing BEHAVIOR requires
accepting the BEHAVIOR Data Bundle's license, and running RoboDojo, BEHAVIOR or HandsOn accepts
NVIDIA's Isaac Sim license agreement. See each simulator's page.
