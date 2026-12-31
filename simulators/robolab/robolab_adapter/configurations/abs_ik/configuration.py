"""Absolute differential IK of the gripper mount (Robotiq base_link), in the arm base."""
import numpy as np

from ..basic import configuration as basic


def layout(limits):
    return basic.layout(limits, tip="flange")


def register(task, cameras, **options):
    from robolab.registrations.droid.auto_env_registrations_abs_ik import auto_register_droid_abs_ik_envs
    auto_register_droid_abs_ik_envs(task_dirs=None, task=task, cameras=cameras, **options)


def command(sim, action, poses):
    pose = poses.get("arm") if poses else None
    if pose is None:
        pose = sim.tip_pose("arm")
    x, y, z, qx, qy, qz, qw = pose
    return np.array([x, y, z, qw, qx, qy, qz, action[-1]])


def arm_profile(rigs, home, base):
    return basic.arm_profile(rigs, home, base, pose=(
        "Absolute poses of the gripper mount, tracked by differential inverse kinematics. "
        "Use small increments and check pose_state for tracking error."))
