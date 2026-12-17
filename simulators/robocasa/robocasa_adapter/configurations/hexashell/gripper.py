"""Grasp, release and grip state.

Adapted from HexaShell (Apache 2.0), benches/arm.py and benches/robocasa/control.py.
"""

import numpy as np

from kinex_sim.manipulation import number

from .motion import fields
from .parameters import (
    EASED_EMPTY_M,
    FINGER_STROKE_M,
    FINGERS_STILL,
    GRIP_STEP,
    GRIP_STEPS_MAX,
    HOLD_MIN_M,
)


def grasp(ctrl, goal):
    fields(goal, (), 'grasp')
    return _grip(ctrl, 0.0)


def release(ctrl, goal):
    fields(goal, ('opening',), 'release')
    return _grip(ctrl, number(goal, 'opening', 0.0, 1.0, 1.0))


def _grip(ctrl, opening):
    """Move the fingers to an opening (0 closed to 1 open, in steps of GRIP_STEP / 2) and wait until they
    stop. A close that stops on something holds it; a partial close that stops wider than asked holds what is
    between the fingers, and after a hold it is a light hold that keeps what stays wider than its gap."""
    level = 1.0 - 2.0 * opening
    ctrl.level = float(np.clip(round(level / GRIP_STEP) * GRIP_STEP, -1.0, 1.0))
    asked = (1.0 - ctrl.level) / 2.0 * FINGER_STROKE_M
    before, was_holding = ctrl.sim.finger_width(), ctrl.holding
    ctrl.holding, ctrl.hold_gap = False, None
    gripper = ctrl.sim.robot.gripper['right']
    steps = 0
    while steps < GRIP_STEPS_MAX:
        at_goal = abs(float(np.asarray(gripper.current_action).reshape(-1)[-1]) - ctrl.level) < 1e-6
        if at_goal and steps >= 2 and ctrl.sim.finger_speed() < FINGERS_STILL:
            break
        yield [ctrl.level]
        steps += 1
    width = ctrl.sim.finger_width()
    done = abs(float(np.asarray(gripper.current_action).reshape(-1)[-1]) - ctrl.level) < 1e-6
    held_back = False
    if not done:
        holding = False
    elif ctrl.level >= 0.9:
        holding = width > HOLD_MIN_M
    elif was_holding:
        holding = width >= asked + EASED_EMPTY_M
        ctrl.hold_gap = asked if holding else None
    else:
        holding = before > asked + 0.002 and width > asked + 0.005
        held_back = before < asked - 0.002 and width < asked - 0.005
        ctrl.hold_gap = asked if holding else None
    ctrl.holding = bool(holding)
    return {'stop_reason': 'reached' if done else 'late', 'steps': steps, 'width_m': width,
            'opening': (1.0 - ctrl.level) / 2.0, 'holding': ctrl.holding, 'held_back': held_back}


def grasped(ctrl):
    return {"gripper": bool(ctrl.holding)}
