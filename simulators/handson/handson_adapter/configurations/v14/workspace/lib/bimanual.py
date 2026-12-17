"""Start with observe(); one stage() at a time. Use follow() to test rigid carry, observe(after=...) for a no-command recheck. Pass watch=previous_state to stage to see the other hand drift. Screen elbow reach and retreat with probe, retarget and measure work in world coordinates. SI; see playbook."""
import json
import math
from contextlib import contextmanager

from kinex import device, lib, plain, pose, world


@contextmanager
def _outcome(op):
    row = {'op': op}
    try:
        yield row
    except Exception as exc:
        row.update(ok=False, error=str(exc) or type(exc).__name__)
        raise
    else:
        row['ok'] = True
    finally:
        print(json.dumps(plain(row), separators=(',', ':'), allow_nan=False))


def _mount(name):
    b = device(name).profile['frames']['base']
    return pose([*b['translation_m'], *b['rotation_xyzw']])


def _arm(side):
    if side not in ('left', 'right'):
        raise ValueError(f'{side!r}: use left or right')
    return side + '_arm'


async def _palm(side):
    name = _arm(side)
    state = await device(name).topic('pose_state').next()
    return _mount(name) * pose(state.transforms[0])


async def _joints(name):
    state = await device(name).topic('joint_state').next()
    values = dict(zip(state.name, state.position, strict=True))
    return [float(values[n]) for n in lib.kinematics.joint_model(name).names]


async def _measure(sides, row):
    # A later read can fail after the wait has advanced the world. Retain the
    # clock, without labeling this as normal feedback until all reads return.
    row['clock'] = await world.now()
    data = {'clock': row['clock']}
    for side in sides:
        data[side] = dict(palm=await _palm(side), arm=await _joints(_arm(side)),
                          hand=await _joints(side + '_hand'))
    return data


def _clock(row, clock):
    # A normal read can coincide with the last tick. Never infer the verdict.
    _, used, limit = clock
    row['clock'] = clock
    row['status'] = 'Normal feedback: no end reported. Did the work follow, stay planted or slip? Check support and effect before continuing. No extra one-shot input.'
    if used == 0:
        row['status'] = ('Normal feedback: no end reported. What must stay free? How far must the effect travel? '
                         'For shared work compare a brace with an opposed hold at the working pose (wuji.tripod for flat sides). Respect fixed sites and order.')
    if 'after_s' in row:
        row['status'] = ('Normal feedback after wait: no end reported. Do not finish on appearance. Order, hold, destination, clearance? '
                         'Check it now or identify what prevents further work. No repeat of an uncertain input.')
    if used is not None and limit is not None:
        row['remaining_s'] = round(limit - used, 6)
        row['remaining_ticks_30Hz'] = max(0, round((limit - used)*30))
        if row['remaining_s'] <= 0:
            row['status'] = 'time limit reached; no more reads or commands'


async def observe(cameras=('head', 'left', 'right'), sides=('left', 'right'), *, after=0.):
    """Read now, or after=seconds for ONE safe no-command wait. Existing targets stay active. Returns (state, images), images a LIST in camera order (use finish(state,file=images), not .values()). state['clock'] is world.now(); state[side] has palm (world RigidTransform), arm, hand (joint lists in model order). Save state for stage(...,watch=state). Normal return is NOT completion; compare effects. A failed read can log wait_returned and clock without images. Stop on lost feedback; do not repeat the wait or command. Terminal rejections propagate."""
    with _outcome('observe') as row:
        delay = float(after)
        if not 0 <= delay < math.inf:
            raise ValueError(f'after={delay}; use finite nonnegative seconds, 0 for an immediate read')
        if delay:
            row['after_s'] = delay
            await world.wait(delay)
            row['wait_returned'] = True
        data = await _measure(sides,row)
        row.update(cameras=cameras, palms={s: data[s]['palm'] for s in sides})
        images = [await device(c + '_camera').topic('image').next() for c in cameras]
        _clock(row, data['clock'])
        return data, images


def _transform(side, target):
    local = _mount(_arm(side)).inv() * pose(target)
    if not local.single:
        raise ValueError(f'{side}: expected one pose at a time; use via for a path')
    # pose() validates numeric rows, but passes existing RigidTransforms through.
    xyz, xyzw = local.translation.tolist(), local.rotation.as_quat().tolist()
    if not all(map(math.isfinite, xyz + xyzw)):
        raise ValueError(f'{side}: nonfinite base target {xyz}, {xyzw}; check the measured frame and fit before sending')
    return dict(translation=dict(zip('xyz', xyz)), rotation=dict(zip('xyzw', xyzw)))


def _limits(model):
    return [(j['limits']['min'], j['limits']['max']) for j in model.joints]


def bounds(name):
    """Return (lower, upper) lists of joint limits in model order, radians for a station hand or arm. Use the full device name, e.g. 'right_hand'. Review FK after adjusting targets; no clipping or motion."""
    with _outcome('bounds') as row:
        model = lib.kinematics.joint_model(name)
        lo, hi = zip(*_limits(model))
        row.update(device=name, joints=list(model.names), lower=lo, upper=hi)
        return list(lo), list(hi)


def _hand_point(model, values):
    import numpy as np
    q = np.asarray(values, dtype=float).reshape(-1).tolist()
    if len(q) != len(model.names):
        raise ValueError(f'got {len(q)} joint targets; supply all {len(model.names)} in model order')
    for name, v, (lo, hi) in zip(model.names, q, _limits(model)):
        if not lo <= v <= hi:
            raise ValueError(f'{name}={v} outside [{lo},{hi}]; inspect bounds(device_name), revise shape and check FK')
    return q


def _references(watch, row):
    angles, palms = {}, {}
    for side, value in (watch or {}).items():
        if side == 'clock':
            row['baseline_clock'] = [float(t) if t is not None else None for t in value]
            if len(row['baseline_clock']) != 3 or not all(t is None or math.isfinite(t) for t in row['baseline_clock']):
                raise ValueError('watch: use the original three-element clock from observe or stage')
            continue
        _arm(side)
        if isinstance(value, dict):
            p = pose(value['palm'])
            if not p.single or not all(map(math.isfinite,[*p.translation,*p.rotation.as_quat()])):
                raise ValueError(f'{side}: watch needs a single finite measured palm')
            palms[side] = p
            value = value['hand']
        q = list(map(float,value))
        if len(q) != 20 or not all(map(math.isfinite, q)):
            raise ValueError(f'{side} watch has {len(q)} entries: supply 20 finite measured angles in model order, radians')
        angles[side] = q
    return angles,palms


def _elbow(q4, base_goal):
    # ROKAE AR5: shoulder and spherical wrist, offsets in mm. The two
    # possible signs of the bend meet only at full extension in this range.
    x,y = math.hypot(332,10.5), math.hypot(278,10.5)
    straight = math.atan2(10.5,332) + math.atan2(10.5,278)
    limit = -1.0472 if q4 < straight else 2.5307
    inner = math.sqrt(x*x+y*y+2*x*y*math.cos(limit-straight))
    distance = 1000*math.dist([0,0,.1745],base_goal.apply([0,0,-.09]))
    return dict(q4_rad=round(q4,5), target_mm=round(distance,2),
                inward_spare_mm=round(distance-inner,2), outward_spare_mm=round(x+y-distance,2))


async def stage(seconds, palms=None, hands=None, *, settle=.18, via=(), watch=None):
    """Execute ONE stage. palms={side: world pose}, hands={side: 20 rad}, side='left'/'right'. Optional watch=previous_state from observe/stage (or {side: that side's state}) also reads those sides and logs changes in world palm mm, unsigned degrees and finger radians, including uncommanded support. With a prior clock also logs elapsed seconds and palm displacement norm / elapsed seconds (not instantaneous speed). watch={side: 20 measured angles} for finger change only. No extra commands, no force or slip verdict. via=[(seconds_from_start, palms_dict, hands_dict), ...] requires identical keys; None means no waypoints. Prevalidate, publish together, wait seconds+settle once, return measured state for active and watched sides. Command residuals are measured minus command. Returns state, NOT the JSON log. ok in the log means feedback returned, NOT arrival, retention or clearance. Negative elbow spare flags a target outside the measured branch's radial envelope. Errors propagate, including terminal waits."""
    with _outcome('stage') as row:
        palms, hands = palms or {}, hands or {}
        duration, extra = float(seconds), float(settle)
        if not 0 < duration <= 120 or not 0 <= extra < math.inf or not (palms or hands):
            raise ValueError(f'need targets, 0 < seconds <= 120 and finite settle >= 0; got {duration}, {extra}')
        sides = sorted(set(palms) | set(hands))
        reference, baseline = _references(watch,row)
        read_sides = sorted(set(sides) | set(reference))
        for side in read_sides:
            _arm(side)
        models = {s: lib.kinematics.joint_model(s + '_hand') for s in hands}
        paths = {s: [] for s in palms}
        fingers = {s: [] for s in hands}
        previous = 0.
        waypoints = () if via is None else via
        for t, ps, hs in [*waypoints, (duration, palms, hands)]:
            t = float(t)
            if not previous < t <= duration or ps.keys() != palms.keys() or hs.keys() != hands.keys():
                raise ValueError(f'at {t}s after {previous}s: use strictly increasing times through {duration}s and unchanged palm/hand keys')
            for s, target in ps.items():
                paths[s].append(dict(time_from_start=t, transforms=[_transform(s, target)]))
            for s, q in hs.items():
                fingers[s].append(dict(time_from_start=t, positions=_hand_point(models[s], q)))
            previous = t
        for s, points in paths.items():
            await device(_arm(s)).topic('pose_target').publish(dict(joint_names=['palm'], points=points))
        for s, points in fingers.items():
            await device(s + '_hand').topic('joint_target').publish(dict(joint_names=list(models[s].names), points=points))
        row.update(sides=sides, requested_wait=duration + extra)
        await world.wait(duration + extra)
        row['wait_returned'] = True
        measured = await _measure(read_sides,row)
        _clock(row, measured['clock'])
        for side, q in reference.items():
            row[side + '_change_rad'] = [round(x-y, 5) for x,y in zip(measured[side]['hand'], q, strict=True)]
        start = row.get('baseline_clock', [None])[0]
        end = measured['clock'][0]
        if start is not None and end is not None and end > start:
            row['watch_dt_s'] = end-start
        for s, old in baseline.items():
            new = measured[s]['palm']
            delta = (new.translation-old.translation)*1000
            row[s + '_palm_change_mm'] = delta.round(2).tolist()
            row[s + '_palm_change_deg'] = round(math.degrees((new.rotation*old.rotation.inv()).magnitude()),2)
            if 'watch_dt_s' in row:
                row[s + '_palm_avg_mm_s'] = round(math.hypot(*delta)/row['watch_dt_s'],2)
        for s, target in palms.items():
            a, b = measured[s]['palm'], pose(target)
            row[s + '_mm'] = ((a.translation - b.translation) * 1000).round(2).tolist()
            row[s + '_deg'] = round(math.degrees((a.rotation * b.rotation.inv()).magnitude()), 2)
            mm = math.hypot(*row[s + '_mm'])
            row[s + '_norm_mm'] = round(mm, 2)
            radial = _elbow(measured[s]['arm'][3], _mount(_arm(s)).inv()*b)
            if min(radial['inward_spare_mm'],radial['outward_spare_mm']) < 0:
                row[s + '_elbow'] = radial
            # Worst rotation-only offset per 100 mm lever arm; not measured slip.
            row[s + '_rotation_mm_per_100mm'] = round(200*math.sin(math.radians(row[s + '_deg'])/2), 2)
        if palms:
            row['review'] = ('Stop on fault or unintended contact. Check palm, joints, both load ends and '
                             'path from last target before rerouting; never chain a missed loaded turn.')
        for s, path in fingers.items():
            row[s + '_dq'] = [round(a-b, 4) for a,b in zip(measured[s]['hand'], path[-1]['positions'])]
        return measured


def follow(before, after, marks_before, marks_after):
    """Check grip or registration across a turn. before/after: measured world poses of palm or other moving reference. marks_before/after: matching Nx3 observed world XYZ in m (e.g. [near, far]), NOT targets or propagated picks. Returns predicted_m and observed minus predicted error_mm, miss_mm per mark. Uses a rigid carry hypothesis, not a grip verdict. No commands."""
    import numpy as np
    with _outcome('follow') as row:
        a, b = np.asarray(marks_before, float), np.asarray(marks_after, float)
        if 0 in a.shape or len(a.shape)!=2 or a.shape[1]!=3 or a.shape!=b.shape:
            raise ValueError(f'point shapes {a.shape}, {b.shape}; supply matching nonempty Nx3 arrays, e.g. [near, far]')
        moved = pose(after) * pose(before).inv()
        if not moved.single:
            raise ValueError('expected one pose at each observation; compare successive samples separately')
        pred = moved.apply(a)
        if not all(map(math.isfinite, pred.ravel())) or not all(map(math.isfinite, b.ravel())):
            raise ValueError(f'predictions {pred}, readings {b}; use finite measured XYZ and reference poses')
        delta = (b-pred)*1000
        result = dict(predicted_m=pred.tolist(), error_mm=delta.tolist(), miss_mm=[math.hypot(*x) for x in delta])
        row.update(result)
        return result


def retarget(palms, actual, desired):
    """Return world palm targets preserving measured offsets: desired * actual.inv() * palm. Supply {side: palm} and two world poses of ONE object/feature; use separately for independent loads. No commands."""
    with _outcome('retarget') as row:
        change = pose(desired) * pose(actual).inv()
        targets = {s: change * pose(p) for s,p in palms.items()}
        row['targets'] = targets
        return targets


def aim(local_point, local_axis, point, axis, rotation):
    """Palm pose putting a held feature at world point with its signed axis aligned. local_point and local_axis are measured in the palm frame (point in metres, axis a direction). rotation is a nearby desired palm scipy Rotation; keeps its twist by shortest correction. Returns a plan only; stage large turns and refit."""
    import numpy as np
    from scipy.spatial.transform import RigidTransform, Rotation
    with _outcome('aim') as row:
        a, b = rotation.apply(local_axis), np.asarray(axis, float)
        lengths = math.hypot(*a), math.hypot(*b)
        if not all(1e-9<n<math.inf for n in lengths):
            raise ValueError(f'axis norms {lengths}; use nonzero vectors, e.g. far minus near endpoint')
        a, b = a/lengths[0], b/lengths[1]
        cosine = float(a @ b)
        if cosine < -.99999:
            raise ValueError(f'axis dot {cosine}: turn ambiguous; choose a closer seed orientation')
        correction = Rotation.from_quat([*np.cross(a,b), 1+cosine])
        turn = correction * rotation
        target = RigidTransform.from_components(-turn.apply(local_point)+point, turn)
        row.update(target=target, correction_deg=math.degrees(correction.magnitude()))
        return target


def axis_error(point, goal, axis, direction=None):
    """Compare a measured point to a goal plane and line. Same frame, metres. axis points in the desired travel direction; optional direction is the measured signed feature axis. Return dict: along_m (positive past goal), transverse_m (point minus goal, axial component removed), miss_mm, and, if given, tilt_deg. No motion."""
    import numpy as np
    with _outcome('axis_error') as row:
        def unit(v):
            n = math.hypot(*v)
            if not 1e-9 < n < math.inf:
                raise ValueError(f'direction norm {n}; refit two distinct endpoints')
            return np.asarray(v, float) / n

        d = unit(axis)
        delta = np.asarray(point, float) - goal
        signed = float(d @ delta)
        transverse = delta - d * signed
        out = dict(along_m=signed, transverse_m=transverse.tolist(), miss_mm=1000*math.hypot(*transverse))
        if direction is not None:
            v = unit(direction)
            out['tilt_deg'] = math.degrees(math.atan2(math.hypot(*np.cross(d,v)), float(d @ v)))
        row.update(out)
        return out


def travel(first, last, axis, *, frames=None):
    """Measure a feature's travel, not the command. first,last: observed world XYZ (m) of the same point, before and after. Optional frames=(support_before,support_after) measured world poses of a moving reference. axis points forward IN THE REFERENCE (world if omitted). Return dict with along_m, transverse_m, cross_mm and world_delta_m. No motion; not a contact test."""
    import numpy as np
    with _outcome('travel') as row:
        a, b, d = (np.asarray(x, float).reshape(3) for x in (first, last, axis))
        length = math.hypot(*d)
        if not (1e-9 < length < math.inf and math.isfinite(math.hypot(*a, *b))):
            raise ValueError(f'axis norm {length}, points {a}, {b}; refit finite XYZ and a nonzero forward direction')
        world_delta = b - a
        if frames is not None:
            start, end = frames
            a = pose(start).inv().apply(a)
            b = pose(end).inv().apply(b)
        d = d / length
        along = float((b-a) @ d)
        lateral = b-a-d*along
        out = dict(along_m=along, transverse_m=lateral.tolist(), cross_mm=1000*math.hypot(*lateral),
                   world_delta_m=world_delta.tolist())
        row.update(out, relative=frames is not None)
        return out


async def probe(side, targets):
    """Screen successive world poses by bounded FK fit seeded at measured joints; no commands. Returns list of {mm,deg,margin_rad,q}. Also logs elbow: each target shoulder-to-wrist radius in mm, inward / outward spare vs the PRIOR q4 branch (measured first, previous fit thereafter). Negative inward spare: can't retract this far on that branch. Negative outward spare: beyond straight. Positive isn't IK. Compare routes, NOT proof of controller path, clearance or speed."""
    from scipy.optimize import least_squares
    with _outcome('probe') as row:
        name = _arm(side)
        m = lib.kinematics.joint_model(name)
        bounds = _limits(m)
        seed = [min(hi, max(lo,v)) for (lo,hi),v in zip(bounds, await _joints(name))]
        inv = _mount(name).inv()
        results, radial = [], []
        for target in targets:
            goal = inv * pose(target)
            if not goal.single or not all(map(math.isfinite,[*goal.translation,*goal.rotation.as_quat()])):
                raise ValueError('probe needs a sequence of individual finite palm poses')
            radial.append(_elbow(seed[3],goal))

            def loss(q):
                p = m.fk(q)
                delta = (p.rotation * goal.rotation.inv()).as_rotvec()
                return [*(p.translation - goal.translation), *(.24 * delta),
                        *(.008 * (a-b) for a,b in zip(q,seed))]

            fit = least_squares(loss, seed, bounds=tuple(zip(*bounds)), max_nfev=55)
            seed = fit.x.tolist()
            results.append(dict(mm=round(1000*math.hypot(*fit.fun[:3]), 2),
                                deg=round(math.degrees(math.hypot(*fit.fun[3:6])/.24), 2),
                                margin_rad=round(min(min(v-lo,hi-v) for v,(lo,hi) in zip(seed,bounds)), 4), q=seed))
        row.update(side=side, estimates=results, elbow=radial)
        return results
