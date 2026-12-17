"""Height control for the lift.

Adapted from HexaShell (Apache 2.0), benches/arm.py and benches/robocasa/control.py.
"""


from kinex_sim.manipulation import number

from .motion import fields, fractions, trapezoid
from .parameters import REST, TORSO_MIN_SPEED, TORSO_SPEED, TORSO_STALL, TORSO_TOL


def move(ctrl, goal):
    fields(goal, ('height_m', 'speed_m_s'), 'move')
    target = number(goal, 'height_m', *ctrl.torso_limits)
    speed = number(goal, 'speed_m_s', TORSO_MIN_SPEED, TORSO_SPEED, TORSO_SPEED)
    return _lift(ctrl, target, speed)


def _lift(ctrl, target, speed):
    """Move the lift to target (m) with its target at most speed (m/s), until it is there and at rest. The
    arm's hold giving way stops it: the lift carries the arm."""
    start = ctrl.torso()
    duration, distance = trapezoid(abs(target - start), speed, 4.0 * speed)
    shares = fractions(duration, distance, abs(target - start))
    ctrl.arm.gave_way = None
    steps, reason, gaps = 0, None, []
    for i in range(len(shares) + 60):
        if i >= len(shares):
            gap = abs(ctrl.torso() - target)
            if gap < TORSO_TOL and abs(float(ctrl.sim.data.qvel[ctrl._torso[1]])) < REST[0]:
                reason = 'reached'
                break
            gaps.append(gap)
            if len(gaps) > TORSO_STALL[1] and gaps[-1 - TORSO_STALL[1]] - gap < TORSO_STALL[0]:
                reason = 'stalled'
                break
        yield [start + (target - start) * float(shares[i] if i < len(shares) else 1.0)]
        steps += 1
        if ctrl.arm.gave_way:
            reason = f'arm_{ctrl.arm.gave_way}'
            break
    height = ctrl.torso()
    if reason != 'reached':
        ctrl.torso_target = height
    return {'stop_reason': reason or 'stalled', 'steps': steps, 'height_m': height,
            'position_error_m': abs(height - target)}
