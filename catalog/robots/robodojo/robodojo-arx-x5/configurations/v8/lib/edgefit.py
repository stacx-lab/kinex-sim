"""Optional stopped-world geometry; no sensing, planning, waits or commands."""
from numbers import Integral

import numpy as np
from kinex.lib import tabletop as _t, wrists as _w

__all__ = ['sheet_point', 'width_yaws']


@_t._operation
def width_yaws(a_xy, b_xy):
    """Base yaw candidates (deg) for a vertical zero-roll pinch ACROSS a long edge's width.

    Mark two distinct ends of its long axis on the same metric world XY plane;
    NOT head image pixels. The two antipodal yaw branches put the pads across
    the width on this X5 mount. Return both for dry review, not an IK choice.
    They are NOT equivalent for roll, directed delivery or body clearance.
    """
    a,b=(_t._vec(v,2) for v in (a_xy,b_xy)); d=b-a
    length=float(np.hypot(*d))
    if length==0:
        raise ValueError('measured end span is zero; mark two distinct material ends before choosing pinch direction')
    axis=float(np.rad2deg(np.arctan2(d[1],d[0])))
    angles=[(axis+offset+180.)%360.-180. for offset in (-90.,90.)]
    return dict(span_m=length,axis_world_deg=axis,mid_xy=(a+d*.5).tolist(),yaw_candidates_deg=angles)


@_t._operation
def sheet_point(report, edge_side, edge_a, edge_b, face_uv, *, edge_on,
                min_edge_sin, min_face_cos):
    """World XYZ (m) for a face mark, conditional on an edge-on planar sheet.

    From one landmarks.snapshot('left','right'): in edge_side mark two separated
    pixels along the edge-on stripe's MIDLINE. In the opposite wrist mark the
    desired point ON that same sheet. Native (u,v), measured q. An arbitrary
    visible line on a broad face does not define its material plane. edge_on=True
    is the observer's assessment, not something this geometry verifies. Set sine
    of minimum endpoint-ray separation and minimum absolute face-ray dot product
    with unit plane normal to suit mark uncertainty. One JSON outcome, None on
    unresolved geometry. Neither result nor diagnostic evaluates contact or fit.
    """
    if edge_on is not True:
        raise ValueError('requires an edge-on sheet and a face mark on that sheet')
    if edge_side not in ('left', 'right'):
        raise ValueError('edge_side must be left or right')
    face_side = 'left' if edge_side == 'right' else 'right'
    limits = _t._vec([min_edge_sin, min_face_cos], 2)
    if min(limits) <= 0 or max(limits) > 1:
        raise ValueError('angle quality limits must be in (0,1]')

    edge, face = (report['arms'][s] for s in (edge_side, face_side))
    stamps = [arm[k] for arm in (edge, face) for k in ('wrist_ns', 'joint_ns')]
    clock, = _t._vec([report['world_s']], 1)
    if (not all(isinstance(v, Integral) and not isinstance(v, bool) and v >= 0 for v in stamps)
            or len(set(stamps)) != 1 or abs(int(stamps[0])-round(clock*1e9)) > 1):
        raise ValueError('need simultaneous wrist images and joints at the paused clock')

    def ray(side, arm, uv):
        return _w._ray(_w._observation((side, arm['q'], uv, arm['wrist_ns'])))

    p, e = ray(edge_side, edge, edge_a)
    _, f = ray(edge_side, edge, edge_b)
    n = np.cross(e, f)
    span = float(np.linalg.norm(n))
    floor = 16*np.finfo(float).eps  # numerical zero only, not mark quality
    if span <= floor or span < limits[0]:
        raise ValueError(f'unresolved stripe endpoint separation: edge_sin={span:g}')
    n /= span
    o, d = ray(face_side, face, face_uv)
    cosine = float(d @ n)
    if abs(cosine) <= floor or abs(cosine) < limits[1]:
        raise ValueError(f'face ray grazes viewing plane: face_cos_abs={abs(cosine):g}')
    depth = float((p-o) @ n / cosine)
    if depth <= 0:
        raise ValueError('intersection not in front of face camera')
    x = o + depth*d
    _, optical = ray(edge_side, edge, (319.5, 239.5))
    if (x-p) @ optical <= 0:
        raise ValueError('intersection not in front of edge camera')
    return dict(xyz=x.tolist(), plane_normal=n.tolist(), edge_sin=span,
                face_cos_abs=abs(cosine), face_range_m=depth)
