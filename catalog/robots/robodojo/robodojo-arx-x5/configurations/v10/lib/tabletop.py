"""Dual ARX X5 tabletop geometry. No sensing, motion, IK, or workspace checks."""
import json
import math
from functools import wraps
from numbers import Real

import numpy as np

# Introspected device profiles. Positions in metres; quaternions in xyzw order.
_HEAD = np.array([0., -.409999996424, 1.307999968529])
_HEAD_Q = [-.965925818296, 0., 0., .258819074932]
_BASE_Q = [0., 0., .707106923696, .707106733684]
_WRIST = [.084842026596, -.000000192024, .050939683379]
_WRIST_Q = [-.612376257239, .612380716671, -.35354422855, .353541638434]
_TCP = [.15007, -.000002, -.00144]


def _operation(fn):
    @wraps(fn)
    def call(*args, **kwargs):
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                result = fn(*args, **kwargs)
            line = json.dumps(dict(op=fn.__name__, ok=True, result=result), allow_nan=False)
        except Exception as exc:  # fail closed, including unavailable/bad FK
            result = None
            line = json.dumps(dict(op=fn.__name__, ok=False, reason=str(exc) or type(exc).__name__))
        print(line)
        return result
    return call


def _vec(values, n):
    if np.ma.isMaskedArray(values) and np.ma.getmaskarray(values).any():
        raise ValueError('missing measurement in coordinate vector')
    raw = np.asarray(values, dtype=object)
    if raw.shape != (n,) or not all(isinstance(x, Real) and not isinstance(x, bool) for x in raw):
        raise ValueError(f'expected {n} real measurements, not flags or strings')
    v = raw.astype(float)
    if not np.isfinite(v).all():
        raise ValueError(f'expected {n} finite scalars')
    return v


def _base(side):
    if side not in ('left', 'right'):
        raise ValueError('side must be left or right')
    return np.array([(-1 if side == 'left' else 1)*.300000011921, -.449999988079, .764999985695])


def _rotate(q, v, inverse=False):
    q = np.asarray(q) / np.linalg.norm(q)
    a = -q[:3] if inverse else q[:3]
    t = 2 * np.cross(a, v)
    return v + q[3]*t + np.cross(a, t)


def _pixel(uv, focal):
    u, v = _vec(uv, 2)
    if not (0 <= u < 640 and 0 <= v < 480):
        raise ValueError('pixel outside native 640x480 frame')
    return [(u-319.5)/focal, (v-239.5)/focal, 1.]


def _head_dir(uv):
    return _rotate(_HEAD_Q, _pixel(uv, 288.132547302797))


@_operation
def head_plane(u, v, z):
    """Return world XYZ at the assumed world plane height z, or None."""
    return _on_plane(u,v,z)


def _on_plane(u,v,z):
    z, = _vec([z], 1)
    d = _head_dir((u, v))  # every in-frame head ray has negative world dz
    t = (z - _HEAD[2]) / d[2]
    if t <= 0:
        raise ValueError('plane not in front of camera')
    return (_HEAD + t*d).tolist()


@_operation
def pixel_waypoints(rows):
    """Convert native head landmarks to standard five-coordinate plan points, without IK or motion.

    Each row is (u,v,feature_plane_z_m,tcp_z_m,base_yaw_deg,base_pitch_deg).
    No shared default height: source, upper face, rim and table can differ.
    Supply only the current stage; keep segment durations separately. None on
    malformed inputs; correct the indicated row instead of sending a prefix.
    """
    points=[]
    for i,row in enumerate(rows,1):
        try:
            u,v,h,z,yaw,pitch=_vec(row,6)
            x,y,_=_on_plane(u,v,h)
            points.append([x,y,float(z),float(yaw),float(pitch)])
        except (TypeError,ValueError) as exc:
            raise ValueError(f'row {i}: {exc}; check native pixel, feature height and TCP height separately') from exc
    if not points:
        raise ValueError('no landmark rows; identify the features for this stage first')
    return points


@_operation
def triangulate(side, head_uv, wrist_uv, joints):
    """Matched point, measured joints at wrist exposure; world midpoint and diagnostics."""
    from kinex import lib

    base = _base(side)
    d = _head_dir(head_uv)
    w = _rotate(_WRIST_Q, _pixel(wrist_uv, 397.041273148777))
    q = _vec(joints, 6).tolist()
    f = lib.kinematics.joint_model(side + '_arm').fk(q)
    b = base + _rotate(_BASE_Q, _vec(f.apply(_WRIST), 3))
    e = _rotate(_BASE_Q, _vec(f.rotation.apply(w), 3))
    d /= np.linalg.norm(d)
    e /= np.linalg.norm(e)
    c = d @ e
    sin2 = 1. - c*c
    # Roundoff guard for the 2x2 normal equations, not an accuracy threshold.
    if sin2 <= math.sqrt(np.finfo(float).eps):
        raise ValueError('nearly parallel rays; change viewpoint')
    delta = b - _HEAD
    h, k = delta @ d, delta @ e
    t, s = (h - c*k)/sin2, (c*h - k)/sin2
    if min(t, s) <= 0:
        raise ValueError('closest point not in front of both cameras')
    p, r = _HEAD + t*d, b + s*e
    return dict(xyz=((p+r)/2).tolist(), ray_gap_m=float(np.linalg.norm(p-r)),
                sin_angle=math.sqrt(sin2))


@_operation
def tcp_xyz(side, joints):
    """World XYZ metres of calibrated pad center for measured model-ordered arm q.

    Use joints at the exposure, not commanded waypoints, for measured tool
    travel. This computes FK only, not finger force or a held item's pose.
    Returns None if geometry/model unavailable. No sensing or movement.
    """
    from kinex import lib
    base = _base(side)
    q = _vec(joints, 6).tolist()
    f = lib.kinematics.joint_model(side + '_arm').fk(q)
    return (base + _rotate(_BASE_Q, _vec(f.apply(_TCP), 3))).tolist()


@_operation
def register_xy(tcp_xy, held_xy, target_xy):
    """Return corrected world TCP xy for *unchanged orientation*: add the measured target-minus-held-feature offset. Does not move, rotate or choose height."""
    delta = _vec(target_xy, 2) - _vec(held_xy, 2)
    return {'delta_xy': delta.tolist(), 'tcp_xy': (_vec(tcp_xy, 2) + delta).tolist()}


def _flange_target(side, x, y, z, yaw, pitch, tool_roll=0.):
    a, b = np.deg2rad(_vec([yaw,pitch], 2)) / 2
    ca, sa, cb, sb = math.cos(a), math.sin(a), math.cos(b), math.sin(b)
    q = [-sa*sb, ca*sb, sa*cb, ca*cb]  # Rz(yaw) Ry(pitch) in arm base
    if tool_roll != 0.:
        h = math.radians(tool_roll) / 2.
        c, s = math.cos(h), math.sin(h)
        i, j, k, w = q
        q = [i*c+w*s, j*c+k*s, k*c-j*s, w*c-i*s]  # right-multiply by tool Rx
    return _flange_for_attitude(side,x,y,z,q)


def _flange_for_attitude(side,x,y,z,q):
    tcp = _rotate(_BASE_Q, _vec([x,y,z], 3) - _base(side), inverse=True)
    return (tcp - _rotate(q, _TCP)).tolist() + list(q)


@_operation
def flange_target(side, x, y, z, yaw, pitch):
    """World pad centre -> base-frame flange [x,y,z,qx,qy,qz,qw], or None."""
    return _flange_target(side, x, y, z, yaw, pitch)
