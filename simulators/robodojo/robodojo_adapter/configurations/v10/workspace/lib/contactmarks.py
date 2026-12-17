"""Place a rigidly held working point, not the wrist, after a known change in attitude. Geometry only."""
import math
import numpy as np
from kinex.lib import tabletop as _t

__all__ = ['tcp_for_mark', 'turned_pose', 'shaft_site']


@_t._operation
def shaft_site(grip_end_xy, working_end_xy, inset_m):
    """Inboard XY pinch site and directed X5 base yaw for a horizontal shaft.

    Both ends measured in WORLD XY metres on the actual shaft plane. Advance
    inset_m from the grip end toward the working end. Yaw for a vertical
    pickup is chosen so a later 90->0 degree pitch presents the working end
    down. Do not swap the ends to shorten wrist travel. Does not choose the
    grasp height, inspect pad width/fixture, check IK or move the tool.
    """
    a,b=(_t._vec(v,2) for v in (grip_end_xy,working_end_xy))
    g,=_t._vec([inset_m],1)
    d=b-a
    length=math.hypot(*d)
    if not 0 < g < length:
        raise ValueError(f'grip inset {g:g} m must lie strictly inside measured shaft span {length:g} m; identify two distinct ends and an exposed pinch site')
    # Tip -> grip end in world XY, minus world-from-base +90 deg yaw.
    yaw=(math.degrees(math.atan2(-d[1],-d[0])) + 90.)%360. - 180.
    return dict(grip_xy=(a+(g/length)*d).tolist(), span_m=length, pick_yaw_deg=yaw)


def _placement(target_xyz, offset_xyz, delta_xyzw):
    target = _t._vec(target_xyz, 3)
    offset = _t._vec(offset_xyz, 3)
    delta = _t._vec(delta_xyzw, 4)
    norm = math.hypot(*delta)
    if abs(norm - 1.) > 1.e-6:
        raise ValueError(f'world attitude change norm={norm:g}; supply a unit [qx,qy,qz,qw]')
    return (target - _t._rotate(delta, offset)).tolist(), delta


@_t._operation
def tcp_for_mark(target_xyz, offset_xyz, delta_xyzw=(0., 0., 0., 1.)):
    """Desired world TCP xyz in metres, or None. One JSON outcome, no sensing/IK/motion.

    offset_xyz = material mark minus measured TCP in WORLD metres at the
    reference attitude. delta_xyzw is the active WORLD rotation from that
    attitude to the desired one, not an absolute base/tool attitude. A grip
    change invalidates the offset. Supply the compatible attitude separately.
    """
    return _placement(target_xyz, offset_xyz, delta_xyzw)[0]


def _matrix(q):
    return np.column_stack([_t._rotate(q, axis) for axis in np.eye(3)])


@_t._operation
def turned_pose(target_xyz, offset_xyz, base_ypr_deg, delta_xyzw):
    """One plan_roll pose [world x,y,z, base yaw,pitch,local roll in degrees].

    Rigid grip, measured WORLD mark-minus-TCP offset and reference tool
    attitude in the ARM BASE (Rz(yaw) Ry(pitch) Rx(roll)). Apply a UNIT
    quaternion change in WORLD axes to BOTH offset and reference attitude.
    target_xyz is the desired material point, not a pivot or travel vector.
    Returns None on bad inputs. Euler angles may be an equivalent branch;
    preview each high/low pose and signed IK targets, never interpolate the
    raw Euler numbers. No motion, clearance, slip or impact check.
    """
    tcp, delta = _placement(target_xyz, offset_xyz, delta_xyzw)
    a,b,c = np.radians(_t._vec(base_ypr_deg, 3))
    ca,cb,cc = np.cos([a,b,c]); sa,sb,sc = np.sin([a,b,c])
    r0 = np.array([[ca*cb,ca*sb*sc-sa*cc,ca*sb*cc+sa*sc],
                   [sa*cb,sa*sb*sc+ca*cc,sa*sb*cc-ca*sc],[-sb,cb*sc,cb*cc]])
    base = _matrix(_t._BASE_Q)
    r = base.T @ _matrix(delta) @ base @ r0
    cp = math.hypot(r[0,0], r[1,0]); pitch=math.atan2(-r[2,0], cp)
    if cp < 1.e-12:
        yaw, roll = math.atan2(-r[0,1], r[1,1]), 0.
    else:
        yaw, roll = math.atan2(r[1,0], r[0,0]), math.atan2(r[2,1], r[2,2])
    return tcp + list(map(math.degrees, (yaw,pitch,roll)))
