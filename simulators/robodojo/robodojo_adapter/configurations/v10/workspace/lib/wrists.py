"""Read-only dual X5 wrist geometry; install alongside kinex.lib.tabletop."""
import math
from numbers import Integral, Real

import numpy as np
from kinex.lib import tabletop as _t

__all__ = ['pair', 'on_plane']


def _observation(obs):
    side, joints, uv, stamp_ns = obs
    base = _t._base(side)
    if isinstance(stamp_ns, bool) or not isinstance(stamp_ns, Integral) or stamp_ns < 0:
        raise ValueError('expected nonnegative integer exposure timestamp (ns)')
    q = _t._vec(joints, 6).tolist()
    local = _t._rotate(_t._WRIST_Q, _t._pixel(uv, 397.041273148777))
    return side, base, q, local, stamp_ns


def _ray(obs):
    from kinex import lib
    side, base, q, local, _ = obs
    f = lib.kinematics.joint_model(side + '_arm').fk(q)
    origin = base + _t._rotate(_t._BASE_Q, _t._vec(f.apply(_t._WRIST), 3))
    direction = _t._rotate(_t._BASE_Q, _t._vec(f.rotation.apply(local), 3))
    norm = np.linalg.norm(direction)
    if norm == 0:
        raise ValueError('invalid zero direction from FK')
    return origin, direction / norm


@_t._operation
def on_plane(view, feature_z):
    """World intersection of one wrist landmark with a known horizontal feature plane.

    view=(side, measured_model_order_q, native_uv, image_stamp_ns). Caller
    checks the q stamp at exposure. Return xyz, range_m and abs_dz of the
    unit ray; nearly horizontal rays amplify plane-height errors. Not a depth
    estimate. Use only if this specific endpoint lies on the assumed plane.
    """
    z, = _t._vec([feature_z], 1)
    o, d = _ray(_observation(view))
    dz = abs(d[2])
    if dz <= math.sqrt(np.finfo(float).eps):
        raise ValueError(f'wrist ray abs_dz={dz:g} is numerically grazing; choose another view')
    scale = (z-o[2])/d[2]
    if scale <= 0:
        raise ValueError(f'plane range={scale:g} m not forward; check feature height and measured q')
    return dict(xyz=(o+scale*d).tolist(), range_m=float(scale), abs_dz=float(dz))


@_t._operation
def pair(first, second, *, max_gap_m, min_sin_angle, stationary=False):
    """One physical landmark. Each observation = (side, q_in_model_order, uv, image_ns).

    Different wrists: require simultaneous frames. Same wrist: different frames
    AND caller confirms the feature stayed fixed throughout. Supply measured q
    at EACH exposure, not a plan/last state. The two quality limits are the
    caller's acceptance criteria for this fit, not calibration constants.
    Return world midpoint (m), gap (m), sin(angle), or None with a diagnostic.
    """
    for value in (max_gap_m, min_sin_angle):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError('quality limits must be finite real scalars')
    if max_gap_m < 0 or not 0 < min_sin_angle <= 1:
        raise ValueError('require gap limit >= 0 and sine limit in (0,1]')
    if type(stationary) is not bool:
        raise ValueError('stationary must be a boolean')
    a, b = _observation(first), _observation(second)
    if a[0] == b[0]:
        if a[-1] == b[-1] or not stationary:
            raise ValueError('one wrist requires distinct exposures of a stationary feature')
    elif a[-1] != b[-1]:
        raise ValueError('two wrist frames must be simultaneous')

    (o, d), (p, e) = _ray(a), _ray(b)
    delta = p - o
    if not np.any(delta):
        raise ValueError('coincident camera origins')
    c = np.clip(d @ e, -1., 1.)
    sin2 = 1. - c*c
    if sin2 <= math.sqrt(np.finfo(float).eps):
        raise ValueError('rays numerically parallel or antiparallel')
    sine = math.sqrt(sin2)
    if sine < min_sin_angle:
        raise ValueError(f'weak viewing angle: sin_angle={sine:g}')
    h, k = delta @ d, delta @ e
    t, s = (h-c*k)/sin2, (c*h-k)/sin2
    if min(t, s) <= 0:
        raise ValueError('closest point not in front of both cameras')
    x, y = o+t*d, p+s*e
    gap = float(np.linalg.norm(x-y))
    if gap > max_gap_m:
        raise ValueError(f'inconsistent rays: ray_gap_m={gap:g}')
    return dict(xyz=((x+y)/2).tolist(), ray_gap_m=gap, sin_angle=sine)
