"""Build the DROID rig from RoboLab's USD joints and Isaac Lab camera configurations.

Run in robolab-native after preparation, with PYTHONPATH=src:simulators/robolab:.runtime/robolab.
"""
from pathlib import Path
import sys

import numpy as np

import rigs

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "simulators/robolab"))

from robolab_adapter.backend import RoboLabSim  # noqa: E402
from robolab_adapter.configurations.abs_ik import configuration as abs_ik  # noqa: E402
from robolab_adapter.configurations.basic import configuration as basic  # noqa: E402


def frame(pos, rot):
    return rigs.transform(pos, rigs.quat_matrix(rot))


def local(prim, index):
    p = prim.GetAttribute(f"physics:localPos{index}").Get()
    q = prim.GetAttribute(f"physics:localRot{index}").Get()
    return frame(p, (q.GetReal(), *q.GetImaginary()))


def revolute(prim):
    axis = prim.GetAttribute("physics:axis").Get()
    bounds = [prim.GetAttribute(f"physics:{key}Limit").Get() for key in ("lower", "upper")]
    return dict(type="revolute", axis=np.eye(3)["XYZ".index(axis)], limits=np.deg2rad(bounds))


def models(path):
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(path)
    arm = []
    grip = [dict(name="finger_joint", type="revolute", parent="base_link", child="drive",
                 axis=[0, 0, 1], limits=[0, 1], velocity=5 / (np.pi / 4))]
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint) or prim.GetName() == "rootJoint":
            continue
        joint = UsdPhysics.Joint(prim)
        parent = joint.GetBody0Rel().GetTargets()[0].name
        child = joint.GetBody1Rel().GetTargets()[0].name
        name = prim.GetName()
        a, b = local(prim, 0), local(prim, 1)
        # A USD joint maps the child to the parent by A * motion(q) * inverse(B).
        if parent.startswith("panda_link"):
            data = dict(type="fixed")
            if name in basic.JOINTS:
                assert np.allclose(b[:3, 3], 0)
                data = revolute(prim)
                data["axis"] = b[:3, :3] @ data["axis"]
                shoulder = name in basic.JOINTS[:4]
                data.update(velocity=2.175 if shoulder else 2.61, effort=87 if shoulder else 12)
            arm.append(dict(name=name, parent="base_link" if parent == "panda_link0" else parent,
                            child="flange" if child == "base_link" else child,
                            origin=a @ np.linalg.inv(b), **data))
        elif prim.IsA(UsdPhysics.FixedJoint):
            grip.append(dict(name=f"{child}_fixed", parent=parent, child=child, type="fixed",
                             origin=a @ np.linalg.inv(b)))
        else:
            # PhysX mimic positions are minus gearing times the drive's angle.
            ratio = next((-attr.Get() for attr in prim.GetAttributes()
                          if attr.GetName().endswith(":gearing")), 1.)
            pivot = f"{child}_pivot"
            grip.append(dict(name="left_outer_knuckle_joint" if name == "finger_joint" else name,
                             parent=parent, child=pivot, origin=a,
                             mimic=("finger_joint", ratio * np.pi / 4, 0), **revolute(prim)))
            grip.append(dict(name=f"{child}_fixed", parent=pivot, child=child,
                             type="fixed", origin=np.linalg.inv(b)))

    def urdf(name, comment, joints):
        return rigs.urdf(name, comment, ["base_link", *(j["child"] for j in joints)], joints)

    return {"devices/arm/arm.urdf": urdf("droid_arm", "DROID Panda through the Robotiq mount.", arm),
            "devices/gripper/gripper.urdf": urdf("droid_gripper",
                "Robotiq 2F-85. Virtual drive finger_joint is normalized closure.", grip)}


def build(scene, intrinsics):
    start = scene.robot.init_state
    home = [start.joint_pos[name] for name in basic.JOINTS]
    base = rigs.pose_frame("world:base", frame(start.pos, start.rot))
    devices = {
        "world": rigs.world("World time and waits for a tabletop arm."),
        "arm": basic.arm_profile(rigs, home, base),
        "gripper": rigs.gripper(
            "gripper", "Robotiq 2F-85 parallel jaws. The TCP is midway between the open pads.",
            "finger_joint", rigs.pose_frame("arm:flange", np.eye(4)),
            rigs.frame("gripper:base", [.1301, 0, 0], [0, 0, 0, 1]),
            quantity="normalized closure", opened=0., closed=1.,
            note="Values above 0.5 close the jaws. All others open them."),
    }
    for name, camera in basic.CAMERAS.items():
        cfg = getattr(scene, camera)
        wrist = name == "wrist_camera"
        parent = "arm:flange" if wrist else "world:base"
        assert cfg.offset.convention == "opengl"
        mount = frame(cfg.offset.pos, cfg.offset.rot) @ np.diag([1, -1, -1, 1])
        where = "on the wrist" if wrist else f"over the {name.split('_')[0]} shoulder"
        devices[name] = rigs.camera(name, f"RGB camera {where}.", intrinsics(camera),
                                    rigs.pose_frame(parent, mount))
    directory = ROOT / "simulators/robolab"
    rigs.write_rig(directory / "rigs/robolab-droid",
                   rigs.workspace("robolab-droid", "DROID", "arm", "Franka Panda with Robotiq 2F-85"),
                   devices, models(scene.robot.spawn.usd_path), adapter=directory / "robolab_adapter",
                   configurations={"abs_ik": {"arm": abs_ik.arm_profile(rigs, home, base)}})


if __name__ == "__main__":
    sim = RoboLabSim()
    try:
        sim.load(sim.default_task, 0)
        build(sim.env.cfg.scene, sim.intrinsics)
    finally:
        sim.close()
