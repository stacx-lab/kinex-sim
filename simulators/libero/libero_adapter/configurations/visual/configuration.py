"""Absolute grip-center goals for the Panda, using the same OSC controller as pose control."""
import numpy as np

from kinex_sim import manipulation
from kinex_sim.core import Action
from kinex_sim.core.actions import Refused

from ..osc import configuration as osc
from ..osc.configuration import CONTROLLER, initialize

TIP = "tcp"

__all__ = ['CONTROLLER', 'TIP', 'advance', 'initialize', 'ACTIONS', 'VisualActions']

ACTIONS = tuple(Action(device, name, 'custom_interfaces/action/Json') for device, name in (
    ('arm', 'move'), ('gripper', 'grasp'), ('gripper', 'release')))


def advance(sim, action, pose, direction):
    # Commands, holds and pose_state use the same point. Only OSC takes a flange target.
    flange = None if pose is None else manipulation.flange(np.asarray(pose), sim._grip[:3, 3])
    return osc.advance(sim, action, flange, direction)


class PointMove(manipulation.Motion):
    """Track one fixed target from successive measurements of the grip center."""

    # OSC may overshoot during a wrist turn before the grip center settles.
    stall_window = 14

    def __init__(self, start, goal, radius):
        if not isinstance(goal, dict) or set(goal) - {'position_m', 'orientation_xyzw'}:
            raise Refused('move takes position_m and optional orientation_xyzw in arm/base')
        position = goal.get('position_m')
        rotation = goal.get('orientation_xyzw', start[3:].tolist())
        for name, values, size in (('position_m', position, 3), ('orientation_xyzw', rotation, 4)):
            if (not isinstance(values, list) or len(values) != size
                    or any(type(v) not in (int, float) for v in values)):
                raise Refused(f'{name} must be a list of {size} numbers')
        target = manipulation.unit_pose(position + rotation, 'grip target')
        super().__init__(start, target, 'standard', radius=radius, tolerance=(.002, .035), max_steps=80)

    def succeeded(self, reason):
        return reason == 'reached'


class VisualActions(manipulation.MotionActions):
    def prepare(self, operation, goal):
        group, name = operation.split('/')
        if name == 'move':
            return PointMove(self.sim.tcp_pose(group), goal, np.linalg.norm(self.sim._grip[:3, 3]))
        if goal != {}:
            raise Refused(f'{name} takes an empty object')
        # Count the last 3% as closed/open. The integrated controller slows near its stops.
        if name == 'grasp':
            return manipulation.Grip(0., .01, True)
        return manipulation.Grip(self.sim.finger_open, .99, False)

    def hold(self, group):
        return self.sim.tip_pose(group).tolist()
