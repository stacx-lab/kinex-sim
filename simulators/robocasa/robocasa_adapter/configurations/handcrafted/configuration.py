"""OSC waypoints and integrated gripper commands for the handcrafted configuration."""
import numpy as np
from scipy.spatial.transform import Rotation

from kinex_sim import manipulation

from ..geometry import FLANGE, matrix, normalized
from ..model import Configuration, Operation
from .descriptions import GRASP, MOVE, MOVE_STEPS, RELEASE

# The openings the fingers settle at under a full command, as fractions of their travel: about 1.2 mm short of
# each finger's stop (measured: 0.001 m closed and 0.0387 m open of 0.04 m).
FINGER_SPAN = (.03, .96)


def move(ctrl, goal):
    return manipulation.motion(goal, ctrl.sim.tcp_pose(), radius=ctrl.tcp_radius, step_limit=MOVE_STEPS)


def grip(name, goal):
    command = manipulation.grip(name, goal, FINGER_SPAN)
    command.command = [1. - 2. * command.command[0]]
    return command


class MotionActions(manipulation.MotionActions):
    def __init__(self, sim):
        super().__init__(sim)
        self.tcp_radius = float(np.linalg.norm(sim._tool[:3, 3]))
        ref = sim.robot.part_controllers['right'].ref_name
        self.grip = np.linalg.inv(sim._in_arm_base('body', FLANGE)) @ sim._in_arm_base('site', ref)
        self.last_site = None

    def prepare(self, operation, goal):
        return self.sim.control.actions[operation].handler(self, goal)

    def hold(self, group):
        return list(self.sim.tip_pose(group))

    def arm_delta(self, pose, driving):
        """OSC tracks the grip site in the arm base. While driving, the delta starts at
        the previous target. Otherwise it starts at the measured site."""
        if pose is None:
            return np.zeros(6)
        osc = self.sim.robot.part_controllers['right']
        site = matrix(pose) @ self.grip
        reference = (self.last_site if driving and self.last_site is not None
                     else self.sim._in_arm_base('site', osc.ref_name))
        self.last_site = site
        turn = Rotation.from_matrix(site[:3, :3] @ reference[:3, :3].T).as_rotvec()
        return normalized(osc, np.r_[site[:3, 3] - reference[:3, 3], turn])


def commands(sim, action, poses):
    mode = 1. if np.any(action[9:12]) else -1.
    return {'right': sim.executor.arm_delta(poses.get('arm'), mode > 0), 'torso': sim._torso(action[8]),
            'base_mode': mode}


configuration = Configuration(MotionActions, commands, {
    'arm/move': Operation(move, MOVE.format),
    'gripper/grasp': Operation(lambda ctrl, goal: grip('grasp', goal), GRASP),
    'gripper/release': Operation(lambda ctrl, goal: grip('release', goal), RELEASE),
})
