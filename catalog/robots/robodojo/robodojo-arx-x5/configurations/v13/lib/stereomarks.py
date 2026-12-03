"""Read-only mark geometry from stopped head/wrist stereo or a stationary hold across two free-wrist views."""
import json

__all__ = ['relative', 'held_offset', 'observer_delta']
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


def _head_ray(uv):
    return T._HEAD, T._head_dir(uv)


def _mark(pair, wrist_ray, px, first_ray=_head_ray):
    h, w = pair
    O, d, N, r = _cone(h, first_ray, px[0])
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
    x, y = t*d, b + u*e  # relative to first camera origin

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


def _camera(report, side, click_px, clock_tol_ns=1):
    paired = isinstance(click_px, (tuple, list))
    px = T._vec(click_px if paired else [click_px, click_px], 2)
    if min(px) <= 0:
        raise ValueError('supply positive click half-width in native pixels')
    T._base(side)
    arm = report['arms'][side]
    stamps = [report['head_ns'], arm['wrist_ns'], arm['joint_ns']]
    if not all(isinstance(i, Integral) and not isinstance(i, bool) and i >= 0 for i in stamps):
        raise ValueError('expected nonnegative integer head, wrist and joint stamps')
    clock, = T._vec([report['world_s']], 1)
    if len(set(stamps)) != 1 or abs(round(clock*1e9)-stamps[0]) > clock_tol_ns:
        raise ValueError('stale or mismatched head/wrist/q vs paused clock; reacquire together')
    q = T._vec(arm['q'], 6).tolist()
    def ray(uv):
        return W._ray(W._observation((side, q, uv, stamps[0])))
    return px, q, stamps[0], ray


def held_offset(report, side, head_uv, wrist_uv, *, click_px):
    """WORLD held mark minus holding TCP (metres). One native head + HOLDING wrist pixel pair from the given stopped snapshot. Choose positive native click half-width or (head,wrist) widths. Returns ok, tcp_m, mark_m, offset_m, click_lo_m/hi_m, gap_m. Only valid for this purchase and attitude. On rejection returns ok=False with reason/next. No new view, motion or seating verdict. Use with a separately measured target at its own height, not a TCP-height projection."""
    try:
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            px, q, stamp, ray = _camera(report,side,click_px)
            mark = _mark((head_uv,wrist_uv),ray,px)
            from kinex import lib
            f = lib.kinematics.joint_model(side+'_arm').fk(q)
            tcp = T._base(side) + T._rotate(T._BASE_Q,T._vec(f.apply(T._TCP),3))
            r = dict(ok=True, side=side, stamp_ns=int(stamp), click_px=px.tolist(), tcp_m=tcp.tolist(),
                     mark_m=mark['xyz_m'], offset_m=(mark['xyz_m']-tcp).tolist(),
                     click_lo_m=(mark['lo_m']-tcp).tolist(), click_hi_m=(mark['hi_m']-tcp).tolist(), gap_m=mark['gap_m'])
    except Exception as exc:
        r = dict(ok=False, reason=str(exc) or type(exc).__name__, next='Recheck feature identity, native pixels, measured holding q and stamps; no offset from cropped, scaled or stale views.')
    print(json.dumps(dict(op='held_offset', **r), allow_nan=False))
    return r


def _difference(A, B):
    delta = np.subtract(A['xyz_m'], B['xyz_m'])
    lo = np.subtract(A['lo_m'], B['hi_m']); hi = np.subtract(A['hi_m'], B['lo_m'])
    signs = ['+' if min(l,n)>1e-10 else '-' if max(h,n)<-1e-10 else 'unresolved'
             for l,h,n in zip(lo,hi,delta)]
    return delta, lo, hi, signs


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
            px, _, stamp, ray = _camera(snapshot_report, side, click_px)
            a, b = [tuple(T._vec(uv, 2) for uv in pair) for pair in (a, b)]
            if any(np.array_equal(u, v) for u, v in zip(a, b, strict=True)):
                raise ValueError('same click reused for both marks in one view; distinct visible identities required')
            marks = {}
            for where, pair in [('a', a), ('b', b)]:
                marks[where] = _mark(pair, ray, px)
            delta, lo, hi, signs = _difference(*marks.values())
            return dict(ok=True, side=side, stamp_ns=int(stamp), click_px=px.tolist() if paired else float(px[0]), marks=marks,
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


def observer_delta(first, second, observer, holding, held, target, *, click_px, stationary=False):
    """WORLD target−held, m. Two stopped reports, SAME free observer at distinct measured poses.

    Each mark = (native observer UV in first report, native observer UV in second).
    Set stationary=True ONLY if the holding hand, purchase and both identified marks
    remained fixed throughout; FK and timestamps cannot verify this. No head clicks.
    Preselect positive click half-width(s) in native px (scalar or first,second).
    Returns nominal points/gaps and conditional click-only bounds/signs; not a
    clearance, support, identity or motion verdict. No capture, movement or retry.
    """
    where = 'inputs'
    try:
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            if not isinstance(observer,str) or not isinstance(holding,str):
                raise ValueError('name the observer and holding sides')
            T._base(holding)
            if observer == holding or stationary is not True:
                raise ValueError('require a free observer distinct from the holding side and explicit stationary=True')
            px, q1, t1, ray1 = _camera(first, observer, click_px, 0)
            _, q2, t2, ray2 = _camera(second, observer, click_px, 0)
            if t1 == t2 or q1 == q2:
                raise ValueError('require distinct measured observer poses and exposure times')
            # Rotating about the same optical centre provides no depth baseline.
            if np.linalg.norm(ray1([319.5,239.5])[0] - ray2([319.5,239.5])[0]) <= 1e-12:
                raise ValueError('coincident observer origins')
            held, target = [tuple(T._vec(uv, 2) for uv in p) for p in (held,target)]
            if any(np.array_equal(u,v) for u,v in zip(held,target,strict=True)):
                raise ValueError('require distinct visible held and target clicks in each image')
            marks = {}
            for where, pair in [('held', held), ('target', target)]:
                marks[where] = _mark(pair, ray2, px, first_ray=ray1)
            delta, lo, hi, signs = _difference(marks['target'], marks['held'])
            r = dict(ok=True, observer=observer, holding=holding, stamps_ns=[int(t1),int(t2)],
                     click_px=px.tolist(), marks=marks, target_minus_held_m=delta.tolist(),
                     click_lo_m=lo.tolist(), click_hi_m=hi.tolist(), sign_xyz=signs)
    except Exception as exc:
        r = dict(ok=False, where=where, reason=str(exc) or type(exc).__name__,
                 next='Check stationary hold, identities, native clicks and measured exposure poses; no partial delta.')
    print(json.dumps(dict(op='observer_delta', **r), allow_nan=False))
    return r
