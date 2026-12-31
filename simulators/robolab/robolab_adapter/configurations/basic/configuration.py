"""DROID's seven absolute joint positions followed by its binary gripper."""
from kinex_sim.core.backend import ActionLayout, CommandGroup

JOINTS = tuple(f"panda_joint{i}" for i in range(1, 8))
CAMERAS = {"left_camera": "over_shoulder_left_camera", "right_camera": "over_shoulder_right_camera",
           "wrist_camera": "wrist_cam"}


def layout(limits, *, tip=None):
    lower, upper = limits.T.tolist()
    return ActionLayout((*JOINTS, "finger_joint"), (
        CommandGroup("arm", tuple(range(7)), tuple(lower), tuple(upper), tip=tip),
        CommandGroup("gripper", (7,), (0.,), (1.,), scalar=True),
    ))


def register(task, cameras, **options):
    from robolab.registrations.droid.auto_env_registrations_jointpos import auto_register_droid_envs
    auto_register_droid_envs(task_dirs=None, task=task, cameras=cameras, **options)


def command(sim, action, poses):
    return action


def arm_profile(rigs, home, base, *, pose=None):
    return rigs.joint("arm", "Seven-axis Franka Panda carrying a Robotiq 2F-85 gripper.",
                      JOINTS, home, base, pose=pose)
