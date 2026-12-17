"""Measure the RoboDojo dual ARX X5 rig and write simulators/robodojo/rigs/robodojo-arx-x5.

Chains come from the X5 URDF; mounts and cameras are measured in the live Isaac
scene. Runs in the native environment after `kinex-sim prepare robodojo`:
    pixi run --frozen -e robodojo-native env PYTHONPATH=src:simulators/robodojo:.runtime/robodojo \
        python tools/robots/build_robodojo.py
"""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "simulators/robodojo"), str(Path(__file__).parent)]

import rigs  # noqa: E402
from robodojo_adapter.backend import RoboDojoSim  # noqa: E402
from robodojo_adapter.configurations import CONFIGURATIONS  # noqa: E402


def link(sim, side, name):
    robot = sim._actuators[side][0]
    pose = sim.env.robot_manager.get_link_pose(robot, name, [0])[0]  # x, y, z, qw, qx, qy, qz
    return rigs.transform(pose[:3], rigs.quat_matrix(pose[3:7]))


def cameras(sim, name, view, parent, mount):
    intrinsics, base = sim.intrinsics(name), rigs.pose_frame(parent, mount)
    clipping = sim._camera(name).get_clipping_range()
    return {key: {name: config.camera.profile(rigs, name, view, intrinsics, base, clipping)}
            for key, config in CONFIGURATIONS.items()}


def main():
    sim = RoboDojoSim()
    sim.reset(sim.default_task, 0)
    source = rigs.urdf_joints(sim.urdf)
    profiles = {name: {} for name in CONFIGURATIONS}
    files = {}

    def add(devices):
        for key, entries in devices.items():
            profiles[key].update(entries)

    for side in ("left", "right"):
        robot = sim._actuators[side][0]
        lower, upper = map(float, robot.gripper_scale)
        flange = link(sim, side, "link6")
        base = rigs.pose_frame("world:base", link(sim, side, "base_link"))
        add({key: config.profiles(rigs, side, base, sim.period) for key, config in CONFIGURATIONS.items()})
        files[f"devices/{side}_arm/arm.urdf"] = rigs.source_arm(
            source, [f"joint{i}" for i in range(1, 7)], f"x5_{side}_arm",
            "RoboDojo ARX X5 arm from Assets/Robots/x5/X5A.urdf: base_link..link6; flange is "
            "the link6 frame.", velocity=sim._limits[side][2] / sim.period)
        files[f"devices/{side}_gripper/gripper.urdf"] = rigs.source_gripper(
            source, f"{side}_gripper", ["joint7", "joint8"], lower, upper, f"x5_{side}_gripper",
            f"RoboDojo ARX X5 {side} parallel gripper on the link6 flange. {side}_gripper is a "
            "geometry-less virtual drive joint carrying the native normalized opening (0 closed, "
            f"1 open); both fingers mimic it as {lower} + {upper - lower} m per unit, upstream's "
            "gripper_scale. Closed targets lie below the finger stop to squeeze an object.")
        position, quaternion = sim.camera_pose(f"{side}_camera")
        optical = rigs.transform(position, rigs.quat_matrix(quaternion))
        add(cameras(sim, f"{side}_camera", f"D435 {{}} camera on the {side} wrist", f"{side}_arm:flange",
                    rigs.relative(flange, optical)))
    position, quaternion = sim.camera_pose("head_camera")
    add(cameras(sim, "head_camera", "Gemini 345Lg {} head camera fixed above the table", "world:base",
                rigs.transform(position, rigs.quat_matrix(quaternion))))
    devices = {"world": rigs.world("World time and waits of a bimanual tabletop station."), **profiles["basic"]}
    changes = {key: {name: profile for name, profile in configured.items() if profile != devices[name]}
               for key, configured in profiles.items()}
    order = ["world", "left_arm", "left_gripper", "right_arm", "right_gripper",
             "head_camera", "left_camera", "right_camera"]
    rigs.write_rig(ROOT / "simulators/robodojo/rigs/robodojo-arx-x5",
                   rigs.workspace("robodojo-arx-x5", "RoboDojo dual ARX X5", "arm", "ARX X5 (dual)"),
                   {name: devices[name] for name in order}, files, configurations=changes,
                   adapter=ROOT / "simulators/robodojo/robodojo_adapter")
    print("rig written", flush=True)
    np.set_printoptions(precision=4)
    sim.close()


if __name__ == "__main__":
    main()
