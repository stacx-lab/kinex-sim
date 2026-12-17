"""HexaShell commands for the four actuators of one kitchen."""
import numpy as np

from ..geometry import FINGERS, FLANGE, TCP, placement
from ..model import Configuration, Operation
from . import arm, base, gripper, torso
from .controller import Goals
from .descriptions import (
    HEXA_DRIVE,
    HEXA_GRASP,
    HEXA_LIFT,
    HEXA_MOVE,
    HEXA_NUMBERS,
    HEXA_PUSH,
    HEXA_RELEASE,
)


def initialize(sim):
    """The hexashell configuration's start: upstream's controllers as its reset leaves them, and the goals that
    command them from now on."""
    site = placement(sim.data.site(sim.robot.part_controllers['right'].ref_name))
    # The grip site OSC tracks, in gripper/tcp and in the flange: both fixed.
    sim.tcp_in_site = np.linalg.inv(placement(sim.data.body(TCP))) @ site
    sim.flange_in_site = np.linalg.inv(placement(sim.data.body(FLANGE))) @ site
    sim._fingers = [(int(sim.model.jnt_qposadr[j]), int(sim.model.jnt_dofadr[j]))
                     for j in (sim.model.joint(name).id for name in FINGERS)]
    return Goals(sim)


def commands(sim, action, poses):
    # Upstream's arm mode keeps the hand in the moving arm base.
    return {'right': sim.executor.arm.command(), 'torso': sim._torso(action[8]), 'base_mode': -1.}


configuration = Configuration(initialize, commands, {
    'arm/move': Operation(arm.move, HEXA_MOVE % HEXA_NUMBERS),
    'arm/push': Operation(arm.push, HEXA_PUSH % HEXA_NUMBERS),
    'gripper/grasp': Operation(gripper.grasp, HEXA_GRASP % HEXA_NUMBERS),
    'gripper/release': Operation(gripper.release, HEXA_RELEASE % HEXA_NUMBERS),
    'base/drive': Operation(base.drive, HEXA_DRIVE % HEXA_NUMBERS),
    'torso/move': Operation(torso.move, HEXA_LIFT % HEXA_NUMBERS),
}, effort_groups=('arm',), grasped=gripper.grasped)
