"""One fixed-base-X bank waypoint for stages.plan_roll. No sensing or motion."""
from math import atan2, cos, degrees, hypot, radians, remainder, sin
from sys import float_info

from kinex.lib import tabletop as _t

__all__ = ['waypoint']


@_t._operation
def waypoint(xyz_m, reference_ypr_deg, bank_deg):
    """World TCP XYZ and base ZYX angles in degrees, signed bank about BASE +X.

    Bank is absolute relative to the supplied reference orientation, not an
    increment on the last waypoint. R_target = Rx(bank) @ R_reference. Use
    the already compensated TCP position: this does NOT pivot about the lip.
    Returns [x,y,z,yaw,pitch,roll] or None and one JSON diagnostic.
    """
    xyz = _t._vec(xyz_m, 3)
    yaw, pitch, roll = _t._vec(reference_ypr_deg, 3)
    bank, = _t._vec([bank_deg], 1)
    y, p, r, b = (radians(remainder(v, 360.0)) for v in (yaw, pitch, roll, bank))
    # Base-X rotation mixes rows 1 and 2 of the reference (row 0 unchanged).
    cy, sy, cp, sp, cr, sr, cb, sb = cos(y), sin(y), cos(p), sin(p), cos(r), sin(r), cos(b), sin(b)
    xx = cy * cp
    yx = cb * sy * cp + sb * sp
    zx = sb * sy * cp - cb * sp
    zy = sb * (sy * sp * sr + cy * cr) + cb * cp * sr
    zz = sb * (sy * sp * cr - cy * sr) + cb * cp * cr
    horiz = hypot(xx, yx)
    if horiz <= 16 * float_info.epsilon:  # numerical singularity, not a workspace limit
        raise ValueError('base ZYX yaw/roll not unique; use an explicitly chosen attitude branch')
    angles = (atan2(yx, xx), atan2(-zx, horiz), atan2(zy, zz))
    return [*xyz.tolist(), *(degrees(a) for a in angles)]
