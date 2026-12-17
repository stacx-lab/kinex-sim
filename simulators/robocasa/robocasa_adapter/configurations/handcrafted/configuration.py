"""OSC waypoints and integrated gripper commands for the handcrafted configuration."""
import numpy as np
from scipy.spatial.transform import Rotation

from kinex_sim import manipulation

from ..geometry import matrix, normalized
from ..model import Configuration, Operation
from .descriptions import GRASP, MOVE, MOVE_STEPS, RELEASE

# The openings the fingers settle at under a full command, as fractions of their travel: about 1.2 mm short of
# each finger's stop (measured: 0.001 m closed and 0.0387 m open of 0.04 m).
FINGER_SPAN = (.03, .96)


def move(ctrl, goal):
    sim = ctrl.sim
    return manipulation.motion(goal, sim.tcp_pose(), radius=sim._tcp_radius, step_limit=MOVE_STEPS)


def grip(name, goal):
    command = manipulation.grip(name, goal, FINGER_SPAN)
    command.command = [1. - 2. * command.command[0]]
    return command


class MotionActions(manipulation.MotionActions):
    def bind(self, sim):
        self.sim = sim

    def prepare(self, operation, goal):
        return self.sim.control.actions[operation].handler(self, goal)

    def hold(self, group):
        return list(self.sim.tip_pose(group))


def arm_delta(sim, pose, desired):
    """The OSC_POSE input for a flange pose target in the arm base, OSC's frame: the delta of the grip site
    it puts, which upstream applies as a policy's. In upstream's arm mode the delta is from where the site is
    now; in its base mode (desired), which moves the previous goal, from the previous target. Zero, upstream's
    idle, while the arm has had no command."""
    if pose is None:
        return np.zeros(6)
    osc = sim.robot.part_controllers['right']
    site = matrix(pose) @ sim._grip
    reference = sim._site if desired and sim._site is not None else sim._in_arm_base('site', osc.ref_name)
    sim._site = site
    return normalized(osc, np.r_[site[:3, 3] - reference[:3, 3],
                                 Rotation.from_matrix(site[:3, :3] @ reference[:3, :3].T).as_rotvec()])


def commands(sim, action, poses):
    # In base mode, the delta is relative to the previous goal in the moving arm base.
    mode = 1. if np.any(action[9:12]) else -1.
    return {'right': arm_delta(sim, poses.get('arm'), mode > 0), 'torso': sim._torso(action[8]),
            'base_mode': mode}


configuration = Configuration(MotionActions, commands, {
    'arm/move': Operation(move, MOVE.format),
    'gripper/grasp': Operation(lambda ctrl, goal: grip('grasp', goal), GRASP),
    'gripper/release': Operation(lambda ctrl, goal: grip('release', goal), RELEASE),
})
