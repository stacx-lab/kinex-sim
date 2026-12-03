"""Small tabletop helpers for reviewing fixed-attitude transfers, registering wrist marks and operating two independent jaws."""
import inspect
from numbers import Integral
from functools import wraps
from kinex import device, world
from kinex.lib import stages as _s, tabletop as _t, wrists as _w


@_t._operation
def fixed_lane(pick_xyz, place_xyz, yaw, pitch, *, source_clear_z, target_clear_z):
    """Build five named stopped stages at ONE attitude: approach, lift, cross, lower, rise.

    Measured world TCP metres (not feature pixels), base angles in degrees. For
    a free overhead lane only. No sensing, IK, motion, jaw commands or claim of
    clearance. Preview all waypoints via stages.plan BEFORE picking, then plan
    only the reviewed phase from fresh joints. Returns dict of waypoint lists,
    None on bad input. Not for side entries or a required reorientation.
    """
    x,y,z=_t._vec(pick_xyz,3).tolist(); X,Y,Z=_t._vec(place_xyz,3).tolist()
    a,b,h,H=_t._vec([yaw,pitch,source_clear_z,target_clear_z],4).tolist()
    if h<=z or H<=Z:
        raise ValueError(f'clearance heights {h,H} must be above pickup/release {z,Z} for this overhead route; inspect heights or use a different path')
    src=[x,y,h,a,b]; dst=[X,Y,H,a,b]
    return dict(approach=[src.copy(),[x,y,z,a,b]],lift=[src.copy()],cross=[dst.copy()],lower=[[X,Y,Z,a,b]],rise=[dst.copy()])


@_t._operation
def wrist_plane(report, side, uv, plane_z, *, min_abs_dz):
    """World XYZ where a stationary wrist pixel ray intersects a known horizontal feature plane.

    Use uv from the native wrist image in this SAME landmarks.snapshot report;
    z in world metres. Caller sets smallest acceptable abs(vertical component)
    of the unit ray; sensitivity grows near grazing incidence. Re-evaluate at
    plausible z bounds if depth is uncertain. Returns XYZ or None. No depth
    measurement, new image acquisition or automatic alignment correction.
    """
    _s._side(side)
    try:
        matched = report['matched_to_paused_clock']
        arm = report['arms'][side]
        q, stamp = arm['q'], arm['wrist_ns']
        joint_ns,world_s=arm['joint_ns'],report['world_s']
    except (KeyError, TypeError) as exc:
        raise ValueError(f'incomplete {side} snapshot ({exc}); pass the WHOLE r from r,images=await lib.landmarks.snapshot(\'{side}\') and mark its wrist image. Do not rebuild r from q or fill missing stamps.') from exc
    if matched is not True:
        raise ValueError('snapshot stamps did not match the paused clock; reacquire before using pixel with FK')
    edge=round(_s._number(world_s)*1e9)
    for ns in (stamp,joint_ns):
        if isinstance(ns,bool) or not isinstance(ns,Integral) or ns<0 or abs(int(ns)-edge)>1:
            raise ValueError(f'wrist/joint stamps {stamp},{joint_ns} vs {edge} ns; use the whole unmodified snapshot and its wrist image, not copied joints')
    z,k=_t._vec([plane_z,min_abs_dz],2)
    if not 0<k<=1:
        raise ValueError('supply min_abs_dz in (0,1] for the unit ray')
    obs=_w._observation((side,q,uv,stamp)); o,d=_w._ray(obs)
    if abs(d[2])<k:
        raise ValueError(f'wrist ray near horizontal: abs(dz)={abs(d[2]):g} < {k:g}; use a better view or matched stereo')
    dist=(z-o[2])/d[2]
    if dist<=0:
        raise ValueError(f'plane at {z:g} not in front of wrist at z={o[2]:g}; check plane and view')
    return (o+dist*d).tolist()


def _checked_args(op):
    """Keep the public signature and report a binding error before any device I/O."""
    def decorate(fn):
        sig=inspect.signature(fn)
        @wraps(fn)
        async def call(*args,**kw):
            try:
                sig.bind(*args,**kw)
            except TypeError:
                with _s._outcome(op) as log:
                    log.update(phase='arguments',expected=str(sig),sent=[])
                    raise
            return await fn(*args,**kw)
        return call
    return decorate


@_checked_args('grip_pair')
async def grip_pair(left, right, *, settle):
    """Command two independent normalized jaw openings before ONE wait; return measured openings.

    Use only where both contacts may change together, at reviewed poses. NOT
    for a sequential handoff. No lift/release decision, arm move, or replay on
    partial publish. Caller inspects actual material and both feedbacks.
    """
    with _s._outcome('grip_pair') as log:
        values=_t._vec([left,right],2).tolist(); dt=_s._number(settle)
        if dt<=0 or min(values)<0 or max(values)>1:
            raise ValueError(f'targets {values}, settle {dt}: use two normalized [0,1] targets and positive wait seconds')
        sides=('left','right'); gs={s:device(s+'_gripper') for s in sides}
        log['before']={s:await _s._opening(gs[s],s) for s in sides}
        log.update(target=values,sent=[],phase='publish')
        for s,v in zip(sides,values):
            await gs[s].topic('target').publish({'data':v}); log['sent'].append(s)
        log['phase']='wait'; await world.wait(dt); log['phase']='feedback'
        log['opening']={s:await _s._opening(gs[s],s) for s in sides}
        return log['opening']
