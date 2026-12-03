"""Compare a matched mark's image travel to a rigid translation. Geometry only; no sensing or motion."""
from numbers import Integral

import numpy as np
from kinex.lib import tabletop as _t

__all__ = ['projected_travel']


def _eye(view):
    # Rows rotate WORLD vectors into optical coordinates. FK is at the fixed
    # observer, not the carrier; calibrated mounts match tabletop.triangulate.
    if isinstance(view, str) and view == 'head':
        return _t._HEAD, np.array([_t._rotate(_t._HEAD_Q, v) for v in np.eye(3)]), 288.132547302797
    if not isinstance(view, (tuple, list)) or len(view) != 2:
        raise ValueError("view must be 'head' or (observer side, actual q at exposure)")
    from kinex import lib
    side, q = view
    base = _t._base(side)
    f = lib.kinematics.joint_model(side + '_arm').fk(_t._vec(q, 6).tolist())
    origin = base + _t._rotate(_t._BASE_Q, _t._vec(f.apply(_t._WRIST), 3))
    axes = [_t._rotate(_t._BASE_Q, _t._vec(f.rotation.apply(_t._rotate(_t._WRIST_Q, v)), 3))
            for v in np.eye(3)]
    return origin, np.array(axes), 397.041273148777


@_t._operation
def projected_travel(view, first, second, tcp_delta_m, depth_anchor_xyz, *, optical_slack_m,
                     click_px, same_facing=False, fixed_observer=False, matched_material=False):
    """first,second=(exposure_ns,u,v) of the SAME material point in native 640x480.
    view='head' or (left/right observer, measured q at exposure). Confirm the eye
    stayed put at BOTH exposures (q/background); never use the moving carrier eye.
    tcp_delta_m is measured world TCP(after)-TCP(before), not goal minus start.
    Confirm carrier attitude stayed fixed; do NOT assume load custody. A held-out
    silhouette extremum need not be the same physical mark across images.

    depth_anchor_xyz: nearby registered world point. At the FIRST exposure assume
    material's OPTICAL Z (not range or world height) is anchor depth +/- optical_slack_m.
    click_px bounds each mark's Euclidean pixel error. Both limits are caller supplied.
    lag_px = rigid prediction minus observation along nominal rigid image travel;
    positive lower bound means under-travel under these assumptions. cross_px is
    observed minus predicted transverse to that axis (+90 degrees in u,v coordinates).
    Bounds include both clicks. No quality threshold. Overlap with zero does NOT
    establish rigidity, penetration, support or clearance. None on bad/degenerate
    inputs (one JSON diagnostic); no camera move, wait, decision or action.
    """
    if same_facing is not True or fixed_observer is not True or matched_material is not True:
        raise ValueError('confirm same facing, fixed observer and matched material with three True flags')
    t0,u0,v0 = first
    t1,u1,v1 = second
    if any(isinstance(t,bool) or not isinstance(t,Integral) or t < 0 for t in (t0,t1)) or t1 <= t0:
        raise ValueError('expected increasing nonnegative integer exposure timestamps (ns)')
    slack, click = _t._vec([optical_slack_m, click_px], 2)
    if min(slack, click) < 0:
        raise ValueError('optical depth slack and click radius must be nonnegative')
    origin, axes, focal = _eye(view)
    uv0,uv1 = (u0,v0),(u1,v1)
    ray0 = _t._pixel(uv0, focal)
    _t._pixel(uv1, focal)
    dc = axes @ _t._vec(tcp_delta_m, 3)
    z0 = axes[2] @ (_t._vec(depth_anchor_xyz, 3) - origin)
    z = np.array([z0-slack, z0+slack])
    if z[0] <= 0 or z[0]+dc[2] <= 0:
        raise ValueError('entire optical depth band must stay in front of camera')

    # Pinhole flow is a fixed numerator divided by z+dz. At any z a first
    # click error is magnified by z/(z+dz) in the predicted final pixel. Both
    # signed residual bounds are linear-fractional in z: extrema at endpoints.
    flow = focal*(dc[:2]-np.array(ray0[:2])*dc[2])
    length = np.linalg.norm(flow)
    if length <= 16*np.finfo(float).eps*focal*np.linalg.norm(dc):
        raise ValueError('no resolvable projected travel direction (zero/radial translation)')
    axis = flow/length
    travel = length/(z+dc[2])
    err = click*(1+z/(z+dc[2]))
    observed = np.subtract(np.asarray(uv1, dtype=float), np.asarray(uv0, dtype=float))
    along = float(observed @ axis)
    cross = float(observed @ [-axis[1],axis[0]])
    return dict(optical_depth_m=z.tolist(), axis_uv=axis.tolist(), rigid_along_px=[min(travel),max(travel)],
                observed_along_px=along, lag_px=[min(travel-along-err),max(travel-along+err)],
                cross_px=[cross-max(err),cross+max(err)])
