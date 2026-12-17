"""Build the four actuator profiles with the kitchen's measured limits."""
import copy

from kinex_sim.core.commands import VELOCITY_TIMEOUT_S

from .arm import Arm
from .configuration import configuration
from .descriptions import HEXA_GAVE_WAY, HEXA_GRASPED, HEXA_NUMBERS


def profiles(rigs, sim, devices, arm, grip, low, high):
    limits = ", ".join(f"{limit:g}" for limit in Arm(sim).torque_max)
    goal_arm = arm(
        "Franka Panda seven-joint arm, moved by goals of gripper/tcp, which its operational-space controller tracks. "
        "Between goals it holds the pose it last reached in arm/base. " + HEXA_GAVE_WAY % HEXA_NUMBERS,
        tip_pose=True, targets=False,
        effort=f"Effort is each joint's motor torque in N m, at most {limits}.")
    goal_arm["operations"]["stop"]["description"] = "End the goal and hold the measured gripper/tcp pose."
    gripper = grip("Panda parallel two-finger gripper, commanded by its grasp and release goals.")
    stop = gripper["operations"].pop("stop")
    gripper["operations"]["grasped"] = rigs.operation(
        HEXA_GRASPED, "topic", "output", "/gripper/grasped", "std_msgs/msg/Bool", rigs.qos(durability="transient_local"))
    gripper["operations"]["stop"] = stop
    base = rigs.locomotion(
        "base", devices["base"]["description"], dict(zip(("vx", "vy", "wz"), zip(low, high))),
        devices["base"]["frames"]["base"], timeout_s=VELOCITY_TIMEOUT_S, goals=("drive",))
    base["operations"]["stop"]["description"] = "End the goal and command zero velocity."
    torso = copy.deepcopy(devices["torso"])
    del torso["operations"]["joint_target"]
    torso["operations"]["stop"]["description"] = "End the goal and hold the measured height."
    return configuration.add_actions(rigs, {"arm": goal_arm, "gripper": gripper, "base": base, "torso": torso})
