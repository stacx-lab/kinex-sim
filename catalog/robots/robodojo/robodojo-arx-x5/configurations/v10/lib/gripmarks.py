"""Image-only arithmetic for a short, closed, fixed-attitude stroke; no sensing or motion."""
import numpy as np
from kinex.lib import tabletop as _t


def _mark(mark):
    u, v, r = _t._vec(mark, 3)
    if not (0 <= u < 640 and 0 <= v < 480 and r >= 0):
        raise ValueError('mark must be native (u,v,radius_px), visible with nonnegative error')
    return np.array([u, v]), r


@_t._operation
def projected_lag(jaw_before, jaw_after, part_before, part_after, axis_uv, geometry_error_px):
    """Compare two matched landmarks in native images of ONE stationary camera.

    Mark=(u,v,radius_px), radius bounds Euclidean marking error. axis_uv points
    along intended projected advance (e.g. [0,1] for down). geometry_error_px
    bounds *differential* image drift even for a rigid grip (perspective,
    off-axis motion/attitude, view/axis registration). Don't use if unknown.
    Positive lag means jaw advanced farther than part along the projected axis.
    Crossing zero is inconclusive, not proof of retention. A signed difference
    can accompany rotation, ordinary bottoming or compliant support, not just
    unwanted slip. Do not infer engagement, height or an action from this alone.
    """
    j0, j1, p0, p1 = map(_mark, (jaw_before, jaw_after, part_before, part_after))
    axis = _t._vec(axis_uv, 2)
    scale = max(abs(axis))
    if scale == 0:
        raise ValueError('axis_uv must give a resolved direction')
    axis = axis / scale
    axis /= np.linalg.norm(axis)
    model, = _t._vec([geometry_error_px], 1)
    if model < 0:
        raise ValueError('geometry_error_px must be a nonnegative bound, not a fit threshold')
    jaw = (j1[0] - j0[0]) @ axis
    part = (p1[0] - p0[0]) @ axis
    lag = jaw - part
    radius = model + sum(m[1] for m in (j0, j1, p0, p1))
    return dict(jaw_px=jaw, part_px=part, lag_px=lag, lag_bounds_px=[lag-radius, lag+radius])
