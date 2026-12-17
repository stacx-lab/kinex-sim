"""Fixed X5 head geometry for one tracked point on a translating held body.
Uses the calibrated head profile in kinex.lib.tabletop. No FK, sensing or motion.
"""
from math import sqrt
from numbers import Integral

import numpy as np
from kinex.lib import tabletop as _t

__all__ = ['translated_point']


def _view(view):
    side, head_ns, joint_ns, uv, tcp = view
    if side not in ('left', 'right'):
        raise ValueError('side must be left or right')
    for ns in (head_ns, joint_ns):
        if isinstance(ns, bool) or not isinstance(ns, Integral) or ns < 0:
            raise ValueError('require measured nonnegative integer timestamps in ns')
    if head_ns != joint_ns:
        raise ValueError('head and carrier joint timestamps do not match at exposure')
    d = _t._head_dir(uv)
    return side, int(head_ns), d / np.linalg.norm(d), _t._vec(tcp, 3)


@_t._operation
def translated_point(before, after, *, fixed_head, same_feature, unchanged_attitude,
                     rigid_translation, min_sin_angle, max_gap_m):
    """Estimate AFTER xyz on the second ray. None + one diagnostic if refused.

    Each view: (carrier_side, head_ns, joint_ns, native_head_uv, measured_tcp_xyz_m).
    Same paused exposure for image and measured model-order q used in tcp_xyz.
    Never substitute goals, arbitrary frame labels or a commanded lift length.
    True flags attest a stationary calibrated head, two observations of the
    same physical mark, unchanged carrier attitude and a positively witnessed
    rigid relative grasp across the translation. Neither the stamps nor fit
    can verify these. Bounds come from the actual click/placement margin.
    Ranges are Euclidean metres. No heading, custody, contact or release test.
    """
    for label, value in [('fixed head',fixed_head), ('same feature',same_feature),
                         ('unchanged attitude',unchanged_attitude),
                         ('rigid translation',rigid_translation)]:
        if value is not True:
            raise ValueError(f'unverified {label}: reobserve rather than extrapolate')
    min_sin, max_gap = _t._vec([min_sin_angle, max_gap_m], 2)
    if not 0 < min_sin <= 1 or max_gap < 0:
        raise ValueError('require sine in (0,1] and nonnegative ray-gap bound in m')
    side0, t0, a, tcp0 = _view(before)
    side1, t1, b, tcp1 = _view(after)
    if side0 != side1 or t1 <= t0:
        raise ValueError('require same carrier and strictly increasing exposure stamps')
    delta = tcp1 - tcp0
    if not np.any(delta):
        raise ValueError('zero measured TCP travel')
    c = np.clip(a @ b, -1., 1.)
    det = 1. - c*c
    if det <= sqrt(np.finfo(float).eps) or sqrt(det) < min_sin:
        raise ValueError(f'insufficient parallax: sin_angle={sqrt(det):g}')
    # Closest rays in AFTER coordinates: first origin virtually translated by delta.
    # b*r1 - a*r0 = delta. Keep after_xyz on the current measured ray.
    h, k = a @ delta, b @ delta
    r0, r1 = (c*k-h)/det, (k-c*h)/det
    if min(r0,r1) <= 0:
        raise ValueError(f'non-forward ranges (m): {r0:g}, {r1:g}')
    gap = float(np.linalg.norm(b*r1 - a*r0 - delta))
    if gap > max_gap:
        raise ValueError(f'inconsistent translation: ray_gap_m={gap:g}')
    return dict(after_xyz_m=(_t._HEAD+b*r1).tolist(), delta_tcp_m=delta.tolist(),
                ranges_m=[float(r0),float(r1)], ray_gap_m=gap, sin_angle=sqrt(det))
