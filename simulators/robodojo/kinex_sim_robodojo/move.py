"""The arms' move action, uni-robot-agent's move (kinex_sim.core.goals): a goal is a pose of the gripper's TCP, which
an arm steps toward in a gear's steps until it is there. This module holds RoboDojo's TCP and its unsafe-motion
bounds. No ROS and no Isaac: a goal, its feedback and its result are the objects of the Json action, and poses are
[x, y, z, qx, qy, qz, qw] in the arm's base."""
import numpy as np

from kinex_sim.core import goals
from kinex_sim.core.goals import FIELDS, LIMITS, MAX_STEPS, PROFILES, WORDS, offset, rotate  # noqa: F401

# The TCP, <gripper>/tcp: RoboEnv's parallel-gripper geometry, the pad centre in the flange frame, turned as the
# flange is. A turn about the TCP sweeps the flange RADIUS away.
TCP = np.array([.15007, -.000002, -.00144])
RADIUS = float(np.linalg.norm(TCP))
TOOL = np.r_[np.c_[np.eye(3), TCP], [[0., 0., 0., 1.]]]
# The most one step may move a TCP (m, rad): of an arm a goal moves, and of one that holds still.
MOVED, HELD = (.2, .8), (.05, .25)


def tcp(pose):
    """The TCP pose of a flange pose."""
    return goals.tcp(pose, TCP)


def flange(pose):
    """The flange pose of a TCP pose."""
    return goals.flange(pose, TCP)


class Motion(goals.Motion):
    """A move of an ARX X5 gripper's TCP (kinex_sim.core.goals.Motion)."""

    radius = RADIUS


def unsafe(moved, moving):
    """The arms a step moved too far, and how far, in words: moved maps each arm to its TCP's (m, rad) over the
    step, and moving names the arms a goal moves; the others hold still."""
    return {arm: f"{arm} moved {distance:.3f} m and {angle:.3f} rad in one step" for arm, (distance, angle) in moved.items()
            if np.any(np.array([distance, angle]) > (MOVED if arm in moving else HELD))}


def motion(goal, pose):
    """The Motion of a goal, the action's object {pose, profile, position_tolerance_m, orientation_tolerance_rad,
    max_steps} with uni-robot-agent's defaults and bounds, for the TCP measured at pose. A ValueError says why it is
    none."""
    return goals.motion(goal, pose, Motion)
