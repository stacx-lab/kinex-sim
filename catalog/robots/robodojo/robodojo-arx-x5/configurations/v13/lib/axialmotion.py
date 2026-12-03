"""Geometry only: one fixed-XY yaw stroke or one world/base-fixed bank pose for preview."""
import math
from numbers import Integral

from kinex.lib import contactmarks as _marks, tabletop as _t

__all__ = ['stroke_xy', 'bank_pose']


@_t._operation
def stroke_xy(x, y, z_start, z_end, yaw_start, yaw_end, pitch_deg, pieces):
    """Five-coordinate stages.plan rows AFTER the measured start. Fixed world TCP XY (metres), fixed base pitch, signed base yaw (degrees, no wrapping), linear z. Supply absolute ends of ONE nonzero stroke up to a half-turn and a segment count; no actuation or return stroke. A fixed TCP is not an off-centre pivot."""
    x,y,z0,z1,a,b,p = map(float, _t._vec([x,y,z_start,z_end,yaw_start,yaw_end,pitch_deg], 7))
    if not 0 < abs(b-a) <= 180:
        raise ValueError('specify one signed nonzero stroke up to a half-turn, without crossing a yaw wrap')
    if isinstance(pieces, bool) or not isinstance(pieces, Integral) or not 1 <= pieces <= 64:
        raise ValueError('pieces must be a whole number from 1 through 64 per preview')
    if abs(b-a)/pieces >= 180:
        raise ValueError('an unsplit half-turn has ambiguous direction; supply intermediate headings')
    return [[x,y,z0+(z1-z0)*(i/pieces),a+(b-a)*(i/pieces),p] for i in range(1,pieces+1)]


@_t._operation
def bank_pose(target_xyz, offset_xyz, base_ypr_deg, axis_xyz, angle_deg, frame):
    """One stages.plan_roll row. target_xyz = desired world mark position (m); offset_xyz = world mark minus TCP in the reference grip (zero if planning pad centre). Rotate the reference base yaw/pitch/roll by a signed angle from reference, about a UNIT 'world' or 'base' axis. No IK, sensing, motion or joint-6 mode."""
    axis = _t._vec(axis_xyz, 3)
    angle, = _t._vec([angle_deg], 1)
    if abs(math.hypot(*axis)-1.) > 1.e-6:
        raise ValueError('supply a unit axis direction, not a target position or displacement')
    if abs(angle) > 180:
        raise ValueError('pose cannot specify a winding count; supply signed bank from reference within a half-turn')
    if frame == 'base':
        axis = _t._rotate(_t._BASE_Q, axis)
    elif frame != 'world':
        raise ValueError("fixed-axis frame must be 'base' or 'world'; local tool roll uses stages.plan_roll")
    h = math.radians(angle)/2
    delta = [*(math.sin(h)*axis/math.hypot(*axis)), math.cos(h)]
    # Reuse the geometry under tabletop._operation; the outer operation owns the single JSON outcome.
    return _marks.turned_pose.__wrapped__(target_xyz, offset_xyz, base_ypr_deg, delta)
