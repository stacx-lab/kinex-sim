"""Joint position and integrated grip targets on topics."""
import numpy as np

from ..model import Configuration


def initialize(sim):
    """The basic configuration's start, once the kitchen has settled under native zero-delta holds: absolute
    joint goals from now on, and the integrated gripper command seeded from the fingers so stop holds them."""
    for part in ('right', 'torso'):
        sim.robot.part_controllers[part].input_type = 'absolute'
    gripper = sim.robot.part_controllers['right_gripper']
    fingers = sim.data.qpos[gripper.qpos_index]
    sim.robot.gripper['right'].current_action = np.clip(
        2 * (fingers - gripper.actuator_min) / (gripper.actuator_max - gripper.actuator_min) - 1, -1, 1)


def commands(sim, action, poses):
    return {'right': action[:7], 'torso': action[8:9]}


configuration = Configuration(initialize, commands)
