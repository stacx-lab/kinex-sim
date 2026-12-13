"""Constant-velocity lead from two manually matched native head marks on one known plane. Geometry only."""
from numbers import Integral

import numpy as np
from kinex.lib import tabletop as _t

__all__ = ['plane_lead']


@_t._operation
def plane_lead(first, second, feature_z_m, lookahead_s):
    """Each mark = (exposure_ns, u, v) of the SAME physical point, fixed head camera.

    World XY (m), XY velocity (m/s), native image slope (pixels/s). Predict
    from second exposure through caller's remaining time to pinch contact (s).
    Assumes constant planar translation and height. No identity, timing,
    visibility, reach, retention or uncertainty verdict. None on invalid input.
    """
    t0, u0, v0 = first
    t1, u1, v1 = second
    for t in (t0, t1):
        if isinstance(t, bool) or not isinstance(t, Integral) or t < 0:
            raise ValueError('use nonnegative integer acquisition stamps (ns)')
    dt = (int(t1) - int(t0)) / 1e9
    if dt <= 0:
        raise ValueError('require two chronologically distinct exposures')
    lead, = _t._vec([lookahead_s], 1)
    if lead < 0:
        raise ValueError('lookahead is seconds forward from second exposure')
    a = np.array(_t._on_plane(u0, v0, feature_z_m)[:2])
    b = np.array(_t._on_plane(u1, v1, feature_z_m)[:2])
    velocity = (b - a) / dt
    pixels = (_t._vec([u1, v1], 2) - _t._vec([u0, v0], 2)) / dt
    return dict(dt_s=dt, uv_px_s=pixels.tolist(), last_xy_m=b.tolist(),
                velocity_xy_m_s=velocity.tolist(), lead_xy_m=(b + velocity * lead).tolist())
