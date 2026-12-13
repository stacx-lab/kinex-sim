"""Signed separation of two visible material marks from one stopped head + wrist snapshot, with native click uncertainty."""
import json

__all__ = ['relative']
from itertools import combinations
from numbers import Integral

import numpy as np
from kinex.lib import tabletop as T, wrists as W


def _cone(uv, ray, px):
    uv = T._vec(uv, 2)
    origin, axis = ray(uv)  # validates native center even if the box was clipped
    axis = axis / np.linalg.norm(axis)
    # Visible part of a native click box. Right and bottom limits are open.
    offsets = np.array([[-1,-1], [1,-1], [1,1], [-1,1]]) * px
    corners = np.clip(uv + offsets, 0, np.nextafter([640., 480.], 0.))
    dirs = np.array([ray(c)[1] for c in corners])
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    normals = np.cross(dirs, np.roll(dirs, -1, axis=0))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    # Orient toward the box interior (center click may itself be on an edge).
    normals *= np.sign(normals @ dirs.sum(axis=0))[:, None]
    radius = np.arccos(np.clip(dirs @ axis, -1, 1)).max()
    return origin, axis, normals, radius


def _mark(pair, wrist_ray, px):
    h, w = pair
    O, d, N, r = _cone(h, lambda uv: (T._HEAD, T._head_dir(uv)), px[0])
    P, e, M, s = _cone(w, wrist_ray, px[1])
    c = np.clip(d @ e, -1., 1.)
    sine2 = 1. - c*c
    if sine2 <= np.sqrt(np.finfo(float).eps):
        raise ValueError('weak stereo: near-parallel nominal lines')
    A = np.vstack([N, M])
    if np.arccos(c) <= r+s+1e-12:
        # Overlapping angular caps need not mean overlapping click boxes. A
        # nonzero shared ray in these pointed cones has an extreme direction
        # on two face planes. Test both signs, conservatively at tangency.
        for n, m in combinations(A, 2):
            edge = np.cross(n, m); length = np.linalg.norm(edge)
            if length > 1e-13:
                dots = A @ (edge / length)
                if dots.min() >= -1e-12 or dots.max() <= 1e-12:
                    raise ValueError('weak stereo: click boxes admit a common far direction')
    b = P-O
    t, u = (b@d - c*(b@e))/sine2, (c*(b@d) - b@e)/sine2
    if min(t, u) <= 0:
        raise ValueError('nominal closest approach not in front of both cameras')
    x, y = t*d, b + u*e  # relative to head origin

    # Intersection of two forward pyramids: A v >= k. Angle guard excludes
    # shared forward directions (unbounded depth). Extrema lie at vertices.
    k = np.r_[np.zeros(4), M @ b]
    vertices = []
    for triple in combinations(range(8), 3):
        i = list(triple)
        if abs(np.linalg.det(A[i])) > 1e-13:
            v = np.linalg.solve(A[i], k[i])
            if np.all(A @ v >= k - 1e-12):
                vertices.append(O + v)
    if not vertices:
        raise ValueError('inconsistent correspondence: no common point in visible click boxes')
    return dict(xyz_m=(O+(x+y)/2).tolist(), gap_m=float(np.linalg.norm(x-y)),
                sin_angle=float(np.sqrt(sine2)), lo_m=np.min(vertices, axis=0).tolist(),
                hi_m=np.max(vertices, axis=0).tolist())


def _relative(snapshot_report, side, a, b, *, click_px):
    """Signed world a minus b in metres. Each mark = (native_head_uv,native_wrist_uv).

    click_px is a half-width in native pixels or a (head,wrist) pair; both axes per view. Caller must
    identify the SAME physical feature in both images, from this stopped report.
    sign_xyz is conditional on that identity, this calibration and these boxes.
    """
    where = 'inputs'
    try:
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            paired = isinstance(click_px, (tuple, list))
            px = T._vec(click_px if paired else [click_px, click_px], 2)
            if min(px) <= 0:
                raise ValueError('supply positive click half-width in native pixels')
            T._base(side)
            arm = snapshot_report['arms'][side]
            stamps = [snapshot_report['head_ns'], arm['wrist_ns'], arm['joint_ns']]
            if not all(isinstance(i, Integral) and not isinstance(i, bool) and i >= 0 for i in stamps):
                raise ValueError('expected nonnegative integer head, wrist and joint stamps')
            clock, = T._vec([snapshot_report['world_s']], 1)
            if len(set(stamps)) != 1 or abs(round(clock*1e9)-stamps[0]) > 1:
                raise ValueError('stale or mismatched head/wrist/q vs paused clock; reacquire together')
            q = T._vec(arm['q'], 6).tolist()
            def ray(uv):
                return W._ray(W._observation((side, q, uv, stamps[0])))
            a, b = [tuple(T._vec(uv, 2) for uv in pair) for pair in (a, b)]
            if any(np.array_equal(u, v) for u, v in zip(a, b, strict=True)):
                raise ValueError('same click reused for both marks in one view; distinct visible identities required')
            marks = {}
            for where, pair in [('a', a), ('b', b)]:
                marks[where] = _mark(pair, ray, px)
            A, B = marks.values()
            delta = np.subtract(A['xyz_m'], B['xyz_m'])
            lo = np.subtract(A['lo_m'], B['hi_m']); hi = np.subtract(A['hi_m'], B['lo_m'])
            signs = ['+' if min(l,n)>1e-10 else '-' if max(h,n)<-1e-10 else 'unresolved'
                     for l,h,n in zip(lo,hi,delta)]
            return dict(ok=True, side=side, stamp_ns=int(stamps[0]), click_px=px.tolist() if paired else float(px[0]), marks=marks,
                        a_minus_b_m=delta.tolist(), click_lo_m=lo.tolist(), click_hi_m=hi.tolist(),
                        sign_xyz=signs)
    except Exception as exc:  # including malformed input and unavailable FK; no partial geometry
        return dict(ok=False, where=where, reason=str(exc) or type(exc).__name__)


def relative(snapshot_report, side, a, b, *, click_px):
    """Measure WORLD a−b in metres from measured q at head/wrist exposure. Each mark =(native_head_uv,native_wrist_uv); click_px is a preselected positive half-width in native pixels, or (head_half_width,wrist_half_width). Supply two distinct visible physical marks, not repeated pixels, symbolic centers without depth, or a new exposure. Returns one dict with ok, a_minus_b_m, click_lo_m, click_hi_m, sign_xyz and marks on success. Unresolved means no signed correction on that coordinate. Click-only bounds assume exact calibration and correspondence; never a support or command verdict. On rejection returns ok=False plus reason; no movement, partial measurement or retry."""
    r = _relative(snapshot_report, side, a, b, click_px=click_px)
    if not r['ok']:
        r['next'] = 'Check actual stamps and same-feature identity in both native images; use a different free view if unresolved, not an inferred offset.'
    print(json.dumps(dict(op='relative', **r), allow_nan=False))
    return r
