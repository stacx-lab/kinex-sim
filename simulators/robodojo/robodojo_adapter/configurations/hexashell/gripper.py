"""X5 gripper grasped topic and grasp and release actions.

Adapted from HexaShell (Apache 2.0), hexashell/motion/driver.py.
"""
from kinex_sim.core.actions import Refused
from kinex_sim.manipulation import number

from ..model import Device, Operation
from .descriptions import HEXA_GRASP, HEXA_GRASPED, HEXA_GRIP, HEXA_RELEASE
from .parameters import (
    FREE_GAP_AT_ZERO,
    FREE_GAP_M,
    FREE_GAP_PER_UNIT,
    GAP0,
    GAP_PER_UNIT,
    GRIP_ACTIONS,
    RELEASE_SHORT,
)


def finger_gap(reading, squeezing):
    """Metres between the finger pads for a gripper reading (an estimate)."""
    if squeezing:
        return max(0., GAP0 + GAP_PER_UNIT * reading)
    return max(0., FREE_GAP_AT_ZERO + FREE_GAP_PER_UNIT * reading)


def grip_still(history, goal):
    if len(history) >= 2 and abs(history[-1] - goal) < .01 and abs(history[-2] - goal) < .01:
        return True
    return len(history) >= 3 and abs(history[-1] - history[-2]) < .004 and abs(history[-2] - history[-3]) < .004


def grasp(arms, side, goal):
    if goal:
        raise Refused(f"a grasp goal has no fields, not {sorted(goal)}")
    return _grip(arms, side, 0.)


def release(arms, side, goal):
    if set(goal) - {"opening"}:
        raise Refused(f"a release goal is {{opening}}, not {sorted(goal)}")
    return _grip(arms, side, number(goal, "opening", 0., 1., 1.))


def _grip(arms, side, goal):
    """Send the gripper an opening and wait until its reading stops changing: what it then holds, by its
    reading."""
    before = float(arms.sim.reading(side))
    was_squeezing = arms.squeezing(side)
    released = arms.held_width[side] if goal > .05 and arms.carrying(side) else None
    arms.grip_goal[side] = goal
    history, steps = [before], 0
    while steps < GRIP_ACTIONS:
        yield
        steps += 1
        history.append(float(arms.sim.reading(side)))
        if steps >= 2 and grip_still(history, goal):
            break
    if goal > before + .05:  # opening: the reading leads the fingers; let them arrive
        for _ in range(2):
            yield
            steps += 1
    reading = float(arms.sim.reading(side))
    squeezing = goal <= .05
    holding = arms.holding(side) if squeezing else False
    if not squeezing or holding is not True:
        arms.grasped[side] = False
        arms.caught_width[side] = arms.held_width[side] = None
    elif not was_squeezing:
        arms.grasped[side] = True  # a new close that stopped on something
        arms.caught_width[side] = arms.held_width[side] = finger_gap(reading, True)
    short = goal > .05 and reading < goal - .05
    caught = bool(short and released is not None and reading < goal - RELEASE_SHORT
                  and finger_gap(reading, False) < released + FREE_GAP_M)
    between = bool(.05 < goal < .95 and reading > goal + .05)
    return {"stop_reason": "caught" if caught else "reached", "steps": steps, "reading": reading,
            "width_m": finger_gap(reading, squeezing), "holding": holding is True,
            "fingers_blocked": holding is None, "opened_short": bool(short), "something_between": between}


def grasped(arms, side):
    return arms is not None and bool(arms.carrying(side))


GRIPPER = Device(HEXA_GRIP, targets=False, operations=(
    Operation("grasped", "topic", "std_msgs/msg/Bool", HEXA_GRASPED, grasped),
    Operation("grasp", "action", "custom_interfaces/action/Json", HEXA_GRASP, grasp),
    Operation("release", "action", "custom_interfaces/action/Json", HEXA_RELEASE, release),
))
