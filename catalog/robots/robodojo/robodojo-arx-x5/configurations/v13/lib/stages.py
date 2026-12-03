"""Optional measured stages for the RoboDojo stepped tabletop world."""
import json
import math
from contextlib import contextmanager
from numbers import Real
from typing import NamedTuple

from kinex import device, lib, world
from kinex.lib.tabletop import _flange_target


class JointPoint(NamedTuple):
    positions: tuple
    time_from_start: float


class Plan(NamedTuple):
    side: str
    names: tuple
    seed: tuple
    deltas: tuple
    points: tuple


@contextmanager
def _outcome(op):
    log = {'op': op}
    try:
        yield log
    except Exception as exc:
        log.update(ok=False, error=type(exc).__name__, message=str(exc))
        print(json.dumps(log))
        raise
    else:
        print(json.dumps(dict(log, ok=True)))


def _side(s):
    if s not in ('left', 'right'):
        raise ValueError("side must be 'left' or 'right'")
    return s


def _number(n):
    if isinstance(n, bool) or not isinstance(n, Real) or not math.isfinite(n):
        raise ValueError('expected a finite number')
    return float(n)


def _nonnegative(n):
    n = _number(n)
    if n < 0:
        raise ValueError('settle and tolerances must be nonnegative')
    return n


async def _snapshot(d):
    # This helper owns the depth=1 subscription. Drop unread cached samples
    # and request the device's retained measurement at this paused world time.
    expected = round((await world.now()).time_s * 1e9)
    ch = d.topic('joint_state', depth=1)
    ch.close()
    state = await ch.next()
    stamp = state.header.stamp
    measured = stamp.sec * 10**9 + stamp.nanosec
    if abs(measured - expected) > 1:
        raise RuntimeError(f'joint_state stamp {measured} ns vs paused world {expected} ns; stop and inspect synchronization before moving')
    return state


async def _opening(d, side):
    s = await _snapshot(d)
    if list(s.name) != [side + '_gripper'] or len(s.position) != 1:
        raise ValueError(f'{side}: expected one measured {side}_gripper joint')
    return _number(s.position[0])


async def _joints(s, names):
    state = await _snapshot(device(s + '_arm'))
    by_name = dict(zip(state.name, state.position, strict=True))
    if set(names) != by_name.keys() or len(state.name) != len(by_name):
        raise ValueError(f'{s}: joint_state names do not match arm model')
    return tuple(_number(by_name[n]) for n in names)


def _delta(goal, measured):
    return tuple(a - b for a, b in zip(goal, measured, strict=True))


def _peak(d):
    return max(map(abs, d))


async def plan(side, points, durations=None, *, home_verified=False):
    """Preview only. TCP points in world metres, angles in arm-base degrees.

    'home' requires home_verified=True (caller observed the initial zero pose).
    durations supplies one positive segment duration per point, not timestamps.
    """
    return await _plan_tcp('plan', side, points, durations, home_verified, 5)


async def plan_roll(side, points, durations=None, *, home_verified=False):
    """Preview only, with explicit local tool roll: (world x,y,z, base yaw,pitch, tool-x roll), degrees.

    Rz(yaw) Ry(pitch) Rx(roll); NOT a base-fixed bank, a wrist joint
    angle, or rotation about an object's outlet. Recompute XYZ to keep the
    held feature over its target. Choose intermediate orientations in clearance.
    Returns a normal Plan for review and a separate move; never publishes.
    """
    return await _plan_tcp('plan_roll', side, points, durations, home_verified, 6)


async def _plan_tcp(op, side, points, durations, home_verified, n, *, target_fn=_flange_target):
    with _outcome(op) as log:
        log['side'] = _side(side)
        points = tuple(points)
        times = None if durations is None else tuple(map(_number, durations))
        if not points or (times is not None and len(times) != len(points)):
            raise ValueError('need one or more points and one duration per point if supplied')
        model = lib.kinematics.joint_model(side + '_arm')
        names = tuple(model.names)
        q = seed = await _joints(side, names)
        deltas, trajectory, t = [], [], 0.
        for i, point in enumerate(points):
            log['waypoint'] = i + 1
            if isinstance(point, str):
                if point != 'home' or home_verified is not True:
                    raise ValueError("only 'home' with verified initial zeros is supported")
                goal = (0.,) * len(names)
            else:
                coords = tuple(map(_number, point))
                if len(coords) != n:
                    raise ValueError(f'{op} requires {n} coordinates per point, got {len(coords)}; check orientation convention')
                target = target_fn(side, *coords)
                goal = tuple(map(_number, model.ik(target, q)))
            d = _delta(goal, q)
            dt = max(.25, _peak(d) / 2.8) if times is None else times[i]
            end = t + dt
            if not t < end <= 120. or round(t * 1e9) == round(end * 1e9):
                raise ValueError('segment times must increase at nanosecond resolution and end by 120 s')
            t, q = end, goal
            trajectory.append(JointPoint(q, t))
            deltas.append(d)
        log.update(seed=seed, max_segment_rad=list(map(_peak, deltas)), duration_s=t)
        return Plan(side, names, seed, tuple(deltas), tuple(trajectory))


async def plan_recorded(side, saved_q, duration):
    """Preview ONE joint segment to a previously measured model-order posture on this side (radians).

    E.g. an open return to an actual nonzero start, AFTER free withdrawal. From a fresh joint
    sample, not the last command; never inserts a home waypoint or sends anything. This is not
    Cartesian straight travel or automatic reversal: review the whole sweep and support. Duration
    in s. Checks endpoint limits and mean rates, not actual tracking, dynamics or obstacles.
    """
    from kinex.lib.tabletop import _vec
    with _outcome('plan_recorded') as log:
        log['side'] = _side(side)
        model = lib.kinematics.joint_model(side+'_arm'); names = tuple(model.names)
        end = tuple(_vec(saved_q,len(names)).tolist()); dt = _number(duration)
        if not 1.e-9 <= dt <= 120.:
            raise ValueError(f'duration {dt:g} s; use a positive, resolvable segment no longer than 120 s')
        seed = await _joints(side,names); delta = _delta(end,seed)
        for j,q,d in zip(model.joints,end,delta,strict=True):
            lo,hi = j['limits']['min'],j['limits']['max']; vmax=j['max_velocity']
            if not lo<=q<=hi or abs(d)>vmax*dt:
                raise ValueError(f"{j['name']}: target {q:g} vs limits [{lo},{hi}], mean {abs(d)/dt:g} vs {vmax} rad/s; verify recorded posture/order and segment time")
        log.update(seed=seed,target=end,max_segment_rad=[_peak(delta)],duration_s=dt)
        return Plan(side,names,seed,(delta,),(JointPoint(end,dt),))


async def move(plans, settle=.1, *, stale_rad=.02, tracking_rad=.12):
    """Publish one or two independent previews before one shared world wait.

    Paired call: move([left_plan, right_plan], settle=.1), not move(L,R).
    Returns per-side final signed residuals (target minus measured, model order).
    A stale seed rejects the batch; excessive final error stops both commanded
    arms at measured posture and raises. Neither path advances to another stage.
    """
    with _outcome('move') as log:
        if isinstance(settle, Plan):
            log.update(phase='preflight', second_plan_side=settle.side, sent=[])
            raise ValueError('second positional argument is a Plan, not settle seconds; review both paths then use move([L,R], settle=.1); nothing sent')
        settle, stale_rad, tracking_rad = map(_nonnegative, (settle, stale_rad, tracking_rad))
        plans = (plans,) if isinstance(plans, Plan) else tuple(plans)
        if len(plans) not in (1, 2) or not all(isinstance(p, Plan) for p in plans):
            raise ValueError('pass one or two plan() results')
        sides = [_side(p.side) for p in plans]
        if len(set(sides)) != len(sides):
            raise ValueError('use only one plan per arm')
        log.update(sides=sides, phase='preflight')
        stale = {p.side: _peak(_delta(p.seed, await _joints(p.side, p.names))) for p in plans}
        log['seed_error_rad'] = stale
        if max(stale.values()) > stale_rad:
            raise ValueError(f'seed error exceeds {stale_rad} rad; replan from measured state')
        # No world.wait between publications: same simulation instant. Transport
        # failures are not transactional; never replay the batch automatically.
        log['sent'] = []
        for p in plans:
            log.update(phase='publish', side=p.side)
            await device(p.side + '_arm').topic('joint_target').publish({
                'joint_names': list(p.names), 'points': [
                    dict(positions=list(pt.positions), time_from_start=pt.time_from_start) for pt in p.points]})
            log['sent'].append(p.side)
        del log['side']
        log.update(phase='wait', wait_s=max(p.points[-1].time_from_start for p in plans) + settle)
        await world.wait(log['wait_s'])
        log['phase'] = 'feedback'
        errs = {p.side: _delta(p.points[-1].positions, await _joints(p.side, p.names)) for p in plans}
        log['final_error_rad'] = errs
        if max(map(_peak, errs.values())) > tracking_rad:
            log.update(phase='stop', stopped=[], stop_errors={})
            for s in sides:
                try:
                    await device(s + '_arm').service('stop')()
                    log['stopped'].append(s)
                except Exception as exc:
                    log['stop_errors'][s] = str(exc)
            raise RuntimeError(f'tracking error exceeds {tracking_rad} rad; check stop acknowledgments, clearance and measured posture')
        return errs


async def grip(side, value, settle=.22):
    """Command normalized opening, wait, and return measured opening (not possession)."""
    with _outcome('grip') as log:
        log['side'] = _side(side)
        g = device(side + '_gripper')
        value, settle = _number(value), _nonnegative(settle)
        if not 0 <= value <= 1:
            raise ValueError('commanded normalized opening must be in [0, 1]')
        before = await _opening(g, side)
        log.update(before=before, target=value, phase='publish')
        await g.topic('target').publish({'data': value})
        log['phase'] = 'wait'
        await world.wait(settle)
        log['phase'] = 'feedback'
        log['opening'] = await _opening(g, side)
        return log['opening']
