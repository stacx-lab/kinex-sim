"""One-feature TCP geometry and explicitly paired jaw commands for the stepped tabletop."""
import math

from kinex import device, world
from kinex.lib import stages as _st, tabletop as _t

__all__ = ['at_feature', 'grip_pair']


@_t._operation
def at_feature(side, uv, feature_z, tcp_heights, pitch_deg, yaw_deg=None):
    """Project ONE native head pixel at its assumed world feature_z (m).

    Return (world x,y,z in m, arm-base yaw,pitch in degrees) rows, or None
    with one diagnostic. tcp_heights must be nonempty ABSOLUTE world heights
    in the requested order; nothing is added. Default yaw faces the feature
    radially from this arm. No IK, reach/contact check, motion or jaw action.
    """
    _st._side(side)
    u, v = _t._vec(uv, 2)
    x, y, _ = _t._on_plane(u, v, feature_z)
    heights = tuple(map(_st._number, tcp_heights))
    if not heights:
        raise ValueError('supply at least one absolute TCP height in world metres')
    pitch = _st._number(pitch_deg)
    if yaw_deg is None:
        dx, dy = (-.3 if side == 'left' else .3)-x, y+.45
        if math.hypot(dx, dy) < 1.e-9:
            raise ValueError(f'radial heading undefined at base XY: dx={dx:g}, dy={dy:g}; supply a measured yaw_deg')
        yaw = math.degrees(math.atan2(dx, dy))
    else:
        yaw = _st._number(yaw_deg)
    return [[x, y, z, yaw, pitch] for z in heights]


async def grip_pair(left, right, settle=.32):
    """Send left then right normalized jaw targets before one shared wait.

    Return fresh measured openings keyed by side, NOT proof of possession.
    Failure raises: stop and inspect. sent lists acknowledged publishes only;
    a failed publish can have unknown delivery. Never roll back or replay.
    """
    with _st._outcome('grip_pair') as log:
        targets = {}
        log.update(phase='preflight', sent=[], targets=targets)
        for side, value in (('left', left), ('right', right)):
            log['side'] = side
            value = _st._number(value)
            if not 0 <= value <= 1:
                raise ValueError('commanded normalized opening must be in [0, 1]')
            targets[side] = value
        del log['side']
        log['wait_s'] = _st._nonnegative(settle)
        if log['wait_s'] <= 0.:
            raise ValueError(f"wait_s={log['wait_s']}: allow positive time for both jaw commands before sampling feedback")
        for side, value in targets.items():
            log.update(phase='publish', side=side)
            await device(side+'_gripper').topic('target').publish({'data': value})
            log['sent'].append(side)
        del log['side']
        log['phase'] = 'wait'
        await world.wait(log['wait_s'])
        openings = {}
        log.update(phase='feedback', opening=openings)
        for side in targets:
            log['side'] = side
            openings[side] = await _st._opening(device(side+'_gripper'), side)
        del log['side']
        return openings
