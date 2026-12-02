# kinex-sim

Run public robotics simulators as managed ROS 2 graphs. One `world` node exposes every
device's topics and services, described by exportable device profiles; world
coordinates native stepping and, when recording, spectator streams. ABC, LIBERO,
RoboTwin (with RoboTwin Plus), RoboDojo, RoboCasa, BEHAVIOR, HandsOn and BiDex-100 have separate native environments managed
with RoboStack and Pixi; Isaac Sim 5.1 (RoboDojo, BEHAVIOR's OmniGibson, HandsOn) runs in a
Python 3.11 worker beside the ROS node.

```bash
bash tools/bootstrap.sh
source .venv/bin/activate
kinex-sim prepare abc
kinex-sim launch abc --execution-mode stepped --record ./recordings/abc
```

- [Design and CLI guide](docs/README.md)
- [ABC devices, assets and examples](docs/abc.md)
- [LIBERO devices, controllers and examples](docs/libero.md)
- [RoboTwin devices, assets and examples](docs/robotwin.md)
- [RoboTwin 2.0-Plus perturbation configurations](docs/robotwin-plus.md)
- [RoboDojo devices, native worker and examples](docs/robodojo.md)
- [RoboCasa mobile manipulator, assets and examples](docs/robocasa.md)
- [BEHAVIOR household activities with the R1Pro](docs/behavior.md)
- [HandsOn dexterous manipulation with two ROKAE arms and Wuji hands](docs/handson.md)
- [BiDex-100 bimanual dexterous manipulation with Franka or Astribot arms and Sharpa hands](docs/bidex.md)
- [Devices, robot catalog and workspace export](docs/devices.md)
- [Using kinex-sim with Kinex](docs/kinex.md)
- [Adding a simulator](docs/adding-a-simulator.md)
