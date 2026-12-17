"""Build the OSC and grip profiles with the kitchen's measured motion limits."""
from .configuration import configuration


def profiles(rigs, sim, arm, gripper, radius):
    # Upstream's OSC_POSE clips each step's change of its goal to these per axis.
    clip = sim.robot.part_controllers["right"].output_max
    osc = f"by at most {clip[:3].max() * 100:g} cm and {clip[3:].max():g} rad per axis every {sim.period:g} s"
    goal_arm = arm("Franka Panda seven-joint arm, moved by goals of gripper/tcp, whose waypoints "
                   "its operational-space controller tracks.", tip_pose=True, targets=False)
    goal_arm["operations"]["stop"]["description"] = "Stop motion and hold the measured flange pose."
    grip = gripper("Panda parallel two-finger gripper, commanded by its grasp and release goals.")
    return configuration.add_actions(rigs, {"arm": goal_arm, "gripper": grip},
                                     period=sim.period, osc=osc, radius=radius)
