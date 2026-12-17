"""Geometry only. workroom compares grip offsets against both the working line and the approaching body. lane checks lines of approach, delivery or sight against links and edges. crossing checks a straight path against a finite opening and range. progress separates plan, support drift, arm miss, grip change and driven motion. Inspect a sweep past a box, track_pair for both ends through a stroke or signed turn (normal=), sector for signed angular progress in a moving frame. No commands. XYZ in metres; use measured landmarks, not just wrist targets."""
import math
from kinex import pose
from kinex.lib.bimanual import _outcome


def box_gap(points, box, size, radius=0.):
    """Minimum gap along a polyline to one static oriented box. points: two or more world XYZ (m); box is its center's world pose; size: full local lengths (m). Discount radius (m) for a carried ball, pad or uncertainty. Return gap_m, center_gap_m, zero-based segment and fraction. Zero center gap anywhere inside. Repeat for each hazard and moving feature. Straight chords only, not actual motion, collision or clearance certification."""
    with _outcome('box_gap') as row:
        inv = pose(box).inv()
        path = [inv.apply(p) for p in points]
        if len(path)<2 or not all(len(p)==3 and math.isfinite(math.hypot(*p)) for p in path):
            raise ValueError(f'{len(path)} points: supply at least two finite XYZ in the same frame')
        if len(size)!=3 or not all(0<x<math.inf for x in size) or not 0<=radius<math.inf:
            raise ValueError(f'box {size}, radius {radius}: use three positive full lengths and a nonnegative radius in m')
        half = [x/2 for x in size]
        best = (math.inf,0,0.)
        for i,(a,b) in enumerate(zip(path,path[1:])):
            # Split at face planes. In each interval the squared distance is quadratic.
            data = list(zip(a,b-a,half))
            cuts = sorted({0.,1.} | {(s*h-x)/v for x,v,h in data if v!=0
                                     for s in (-1,1) if 0<(s*h-x)/v<1})
            for l,r in zip(cuts,cuts[1:]):
                mid = (l+r)/2
                active = [(x-math.copysign(h,x+mid*v),v) for x,v,h in data if abs(x+mid*v)>h]
                scale = sum(v*v for d,v in active)
                t = l if scale==0 else max(l,min(r,-sum(d*v for d,v in active)/scale))
                gap = math.hypot(*(max(abs(x+t*v)-h,0.) for x,v,h in data))
                best = min(best,(gap,i,float(t)))
        gap,i,t = best
        out = dict(gap_m=gap-float(radius), center_gap_m=gap, segment=i, fraction=t)
        row.update(out)
        return out


def lane(start, end, chains, *, radius=0., angle_deg=0., steps=64):
    """Screen one finite straight lane against fixed polylines, e.g. wuji.fingers output. start, end and chains=[ [xyz0,xyz1,...], ... ] in same frame, m. At each station s sample the distance to every segment minus the allowance (radius + s*tan(angle_deg)) (combined thickness and directional spread). Returns minimum sampled gap_mm, lower_mm including sampling uncertainty, zero-based chain, segment and station_mm. Spherical allowance at each sample, including ends. Compare layouts at the actual time of work; not a force, visibility, clearance or delivery verdict."""
    with _outcome('lane') as row:
        out = _lane(start,end,chains,radius,angle_deg,steps)
        row.update(out)
        return out


def workroom(length, stations, along, chains, lanes, *, inset, shifts=(0.,)):
    """Compare offsets of a grip along a finite side BEFORE pickup. Metres. length = usable side length; stations = signed positions from midpoint along side of ALL participating pad centers, pooling open and occupied estimates. inset = required end margin. along = side direction at work. chains = full holding hand polylines (e.g. fingers output) at work. lanes = {label:(start_xyz, end_xyz, combined_radius)} in same frame as chains; include both working travel and material behind it. shifts = candidate translations of the entire grip along side. Returns common interval_mm (empty if reversed) and one row per shift: end_mm (spare after inset) and lane results as in lane, plus length_mm. Negative end excludes; positive lower_mm only clears these modeled lines. No motion, IK, grip, thickness or effect inference."""
    with _outcome('workroom') as row:
        length, inset = float(length), float(inset)
        y, offsets = list(map(float,stations)), list(map(float,shifts))
        vec = list(map(float,along))
        size = math.hypot(*vec)
        if len(vec)!=3 or not 1e-9<size<math.inf:
            raise ValueError('use nonzero finite XYZ along the usable side at work')
        if not (0<length and 0<=inset and y and offsets and all(math.isfinite(4000*x) for x in [length,inset,*y,*offsets])):
            raise ValueError('need positive length, nonnegative inset and nonempty finite stations and shifts in m')
        if not lanes or not all(isinstance(k,str) and k for k in lanes):
            raise ValueError('label each occupied lane with a nonempty string')
        lo,hi = -length/2+inset-min(y), length/2-inset-max(y)
        links = [list(map(tuple,f)) for f in chains]
        results = []
        for shift in offsets:
            delta = [shift*(x/size) for x in vec]
            def relative(p):
                return [float(x)-d for x,d in zip(p,delta,strict=True)]
            gaps = {}
            for name,(a,b,r) in lanes.items():
                a,b = relative(a),relative(b)
                check = _lane(a,b,links,float(r),0.,64)
                gaps[name] = dict(check,length_mm=1000*math.dist(a,b))
            results.append(dict(shift_mm=1000*shift, end_mm=1000*min(shift-lo,hi-shift), lanes=gaps))
        out = dict(interval_mm=[1000*lo,1000*hi], choices=results)
        row.update(out)
        return out


def _lane(start, end, chains, radius, angle_deg, steps):
    if type(steps) is not int or not 1<=steps<=4096:
        raise ValueError('use 1..4096 sampling intervals')
    if not (0<=radius<math.inf and 0<=angle_deg<90):
        raise ValueError('need a finite nonnegative radius and half-angle in [0,90) degrees')
    def xyz(p):
        x,y,z = map(float,p)
        if not all(map(math.isfinite,(x,y,z))):
            raise ValueError('need finite lane and polyline XYZ in metres')
        return x,y,z
    a,b = xyz(start),xyz(end)
    length = math.dist(a,b)
    slope = math.tan(math.radians(angle_deg))
    if not (length>1e-9 and math.isfinite(1000*(radius+length*(1+slope)))):
        raise ValueError('need a nonzero finite path; check range and units')
    edges = []
    for i,chain in enumerate(chains):
        pts = list(map(xyz,chain))
        if len(pts)<2:
            raise ValueError('each chain needs at least two XYZ points')
        for j,(p,q) in enumerate(zip(pts,pts[1:])):
            u = tuple(y-x for x,y in zip(p,q))
            edges.append((i,j,p,u,sum(x*x for x in u)))
    if not edges:
        raise ValueError('need at least one polyline')
    best = (math.inf,0,0,0.)
    for k in range(steps+1):
        s = length*k/steps
        loc = tuple(x+(y-x)*k/steps for x,y in zip(a,b))
        for i,j,p,u,den in edges:
            d = tuple(x-y for x,y in zip(loc,p))
            t = 0. if den==0 else min(1.,max(0.,sum(x*y for x,y in zip(d,u))/den))
            gap = math.hypot(*(x-t*y for x,y in zip(d,u)))-radius-s*slope
            best = min(best,(gap,i,j,s))
    gap,i,j,s = best
    # Distance to a fixed set changes by at most the step in position.
    lower = gap - (1+slope)*length/(2*steps)
    if not math.isfinite(1000*lower):
        raise ValueError('unrepresentable lane gap; check units and endpoints')
    return dict(gap_mm=1000*gap, lower_mm=1000*lower, chain=i, segment=j, station_mm=1000*s)


def crossing(origin, direction, frame, size, *, radius=0., length=None):
    """Straight axis against a rectangular window. origin XYZ, signed direction, window pose (local XY plane centered at origin of frame), full size [width,height], m. radius: optional round section normal to axis. length: observed/available axial range or None. Returns center station from origin (negative behind), axial half-span, local XY, signed edge insets after oblique projection, and range spare to center and to farthest part of footprint, all mm. For the whole section to cross forward require station_mm >= axial_half_span_mm as well as range. Assumes a straight parallel bundle; insets refer to the extended axis, NOT proof of passage. Check both faces, other obstructions, uncertainty and actual destination. No commands."""
    with _outcome('crossing') as row:
        window = pose(frame)
        p, v, dims = (list(map(float,a)) for a in (origin,direction,size))
        if not window.single or (len(p),len(v),len(dims))!=(3,3,2):
            raise ValueError('need one window pose, two XYZ vectors and two full lengths')
        if not all(map(math.isfinite,[*p,*v,*window.translation,*window.rotation.as_quat()])):
            raise ValueError('use finite origin, direction and frame')
        if not all(0<d<math.inf for d in dims) or not 0<=radius<math.inf:
            raise ValueError('need positive finite window lengths and nonnegative finite radius')
        if length is not None and not 0<=length<math.inf:
            raise ValueError('use nonnegative finite length in m or None for unknown range')
        inv = window.inv()
        x,y,z = inv.apply(p)
        a,b,c = inv.rotation.apply(v)
        norm = math.hypot(a,b,c)
        if not 1e-9<norm<math.inf or abs(c)<1e-6*norm:
            raise ValueError('nonzero direction crossing the plane required; recheck grazing incidence')
        distance = -float(z)*(norm/float(c))
        hit = [x-z*(a/c),y-z*(b/c)]
        radii = [radius*math.hypot(1.,t/c) for t in (a,b)]
        extra = radius*(math.hypot(a,b)/float(abs(c)))
        result = dict(station_mm=1000*float(distance), xy_mm=[1000*float(h) for h in hit],
                      inset_mm=[1000*float(d/2-abs(h)-r) for d,h,r in zip(dims,hit,radii)],
                      axial_half_span_mm=1000*float(extra), center_spare_mm=None, full_spare_mm=None)
        if length is not None:
            result.update(center_spare_mm=1000*float(length-distance),
                          full_spare_mm=1000*float(length-distance-extra))
        values = [*result['xy_mm'], *result['inset_mm'], result['station_mm'], result['axial_half_span_mm'],
                  result['center_spare_mm'], result['full_spare_mm']]
        if not all(math.isfinite(n) for n in values if n is not None):
            raise ValueError('unrepresentable crossing in mm; check scales and incidence')
        row.update(result)
        return result


def progress(axis, carrier, support, marks, *, driven=None):
    """Where did useful travel change? axis in support coordinates; carrier and support EACH (measured_before, planned_after, measured_after) world poses. Repeat a fixed frame three times if stationary. marks={'edge': (before_xyz, after_xyz), ...}: same independent world picks in m on the carried item. Optional driven=similar mapping on a SEPARATE affected object. Returns signed mm per mark: plan + support_delta + tracking_delta + carry_delta = observed. Substitutes actual support, then actual palm, then actual landmark. Also observed XYZ change in support axes (mm) and driven gains. Compare before and after one intact interval only. Not causal or proof of contact; no commands."""
    with _outcome('progress') as row:
        direction = list(map(float,axis))
        length = math.hypot(*direction)
        if len(direction)!=3 or not 1e-9<length<math.inf:
            raise ValueError('axis needs three finite components and nonzero length')
        unit = [x/length for x in direction]
        p,g,q = map(pose,carrier)
        a,h,b = map(pose,support)
        if not all(t.single and all(map(math.isfinite,[*t.translation,*t.rotation.as_quat()]))
                   for t in (p,g,q,a,h,b)):
            raise ValueError('use three individual finite poses each for carrier and support')
        effects = driven or {}
        if not marks or set(marks) & set(effects):
            raise ValueError('need named carried marks distinct from driven marks; do not substitute payload for tool')
        observed, change, stages = {}, {}, {}
        for label,(x,y) in {**marks,**effects}.items():
            if len(x)!=3 or len(y)!=3 or not all(map(math.isfinite,[*x,*y])):
                raise ValueError(f'{label}: supply two visible finite XYZ, not a hidden or propagated pick')
            start,end = a.inv().apply(x),b.inv().apply(y)
            change[label] = ((end-start)*1000).tolist()
            observed[label] = sum(u*v for u,v in zip(change[label],unit))
            if label in marks:
                local = p.inv().apply(x)
                goal = g.apply(local)
                chain = [start,h.inv().apply(goal),b.inv().apply(goal),b.inv().apply(q.apply(local)),end]
                gains = [1000*sum(u*v for u,v in zip(t-s,unit)) for s,t in zip(chain,chain[1:])]
                stages[label] = dict(zip(('plan','support_delta','tracking_delta','carry_delta'),gains))
        out = dict(observed_mm=observed, change_mm=change, terms_mm=stages)
        row.update(out,axis=unit)
        return out


def track_pair(samples, axis, *, normal=None):
    """Check two ends through a stroke, push, lift or release. samples=[(support_pose,mark_a,mark_b), ...] in world metres at successive observations. Use the same identifiable points in the same order. Use a repeatable frame on the support to check useful motion, or the measured palm to check grip drift. axis is forward in that frame. Returns local XYZ, projected stations, span, signed B−A lead, each step along and across, and net advance in mm. Per step: mid_step_mm is the XYZ mean of both displacements, half_change_mm is half the norm of their difference, turn_deg the unsigned change in A→B direction (None for coincident marks). A changing span questions correspondence. For tipping add normal=up, perpendicular to axis, both in support coordinates. A=base, B=turning end. Phase starts along −axis (0°), rises to normal (90°), continues toward axis (180°). Returns unwrapped phase_deg and signed step_deg, projected span_mm in the turn plane (projected_mm), both ends' tangent_mm along the previous positive tangent, gain_mm=B−A. Keep labels and directions fixed; need distinct matched ends and short visible steps. Not axial roll, contact, or motion between samples. No commands."""
    with _outcome('track_pair') as row:
        n = list(map(float,axis))
        length = math.hypot(*n)
        if len(n)!=3 or not 1e-9<length<math.inf:
            raise ValueError(f'axis {n}: supply a finite nonzero XYZ direction in support coordinates')
        n = [x/length for x in n]
        local,stations,span = [],[],[]
        for frame,a,b in samples:
            f = pose(frame)
            pair = [list(map(float,p)) for p in (a,b)]
            if not f.single or any(len(p)!=3 for p in pair):
                raise ValueError('each observation needs one support pose and two XYZ picks')
            points = [(f.inv().apply(p)*1000).tolist() for p in pair]
            if not all(math.isfinite(x) for p in points for x in p):
                raise ValueError('use finite measured poses and marks; do not bridge hidden intervals')
            local.append(points)
            stations.append([sum(x*y for x,y in zip(p,n)) for p in points])
            span.append(math.dist(*points))
        if len(local)<2:
            raise ValueError('need at least two observations of the same pair')
        steps,across,mid,half,turn = [],[],[],[],[]
        chords = [[y-x for x,y in zip(a,b)] for a,b in local]
        for i in range(1,len(local)):
            a,b = local[i-1]
            c,d = local[i]
            mid.append([.5*(u+v-x-y) for x,y,u,v in zip(a,b,c,d)])
            half.append(.5*math.dist(chords[i],chords[i-1]))
            if min(span[i-1],span[i])<1e-9:
                turn.append(None)
            else:
                u,v = [[x/span[j] for x in chords[j]] for j in (i-1,i)]
                turn.append(math.degrees(2*math.asin(min(1.,.5*math.dist(u,v)))))
            advance = [x-y for x,y in zip(stations[i],stations[i-1])]
            steps.append(advance)
            across.append([math.hypot(*(x-y-d*u for x,y,u in zip(end,start,n)))
                           for start,end,d in zip(local[i-1],local[i],advance)])
        out = dict(local_mm=local, station_mm=stations, span_mm=span,
                   mid_step_mm=mid, half_change_mm=half, turn_deg=turn,
                   lead_mm=[b-a for a,b in stations], steps_mm=steps, across_mm=across,
                   net_mm=[b-a for a,b in zip(stations[0],stations[-1])])
        if normal is not None:
            up = list(map(float,normal))
            size = math.hypot(*up)
            if len(up)!=3 or not 1e-9<size<math.inf:
                raise ValueError('normal needs a finite nonzero XYZ in support coordinates')
            up = [x/size for x in up]
            if abs(sum(x*y for x,y in zip(up,n)))>1e-6:
                raise ValueError('choose an axis in the support plane, perpendicular to normal')
            height = [sum(x*y for x,y in zip(d,up)) for d in chords]
            plane = list(zip(out['lead_mm'],height))
            length2 = [math.hypot(x,z) for x,z in plane]
            if not all(1e-6<r<math.inf for r in length2):
                raise ValueError('projected endpoints coincide or overflow; check direction, marks and scale')
            raw = [math.degrees(math.atan2(z,-x)) for x,z in plane]
            phase = [raw[0]]
            delta, tangent = [], []
            for i,(x,z) in enumerate(plane[:-1]):
                change = math.remainder(raw[i+1]-raw[i],360.)
                if abs(change)>=180.-1e-8:
                    raise ValueError('ambiguous half-turn: need shorter intervals and known end labels')
                delta.append(change)
                phase.append(phase[-1]+change)
                # Increasing phase follows (sin(theta),cos(theta)) = (z,-x)/r.
                q = [(z*u-x*v)/length2[i] for u,v in zip(n,up)]
                tangent.append([sum(t*(j-k) for t,j,k in zip(q,b,a))
                                for a,b in zip(local[i],local[i+1])])
            out.update(phase_deg=phase,step_deg=delta,projected_mm=length2,
                       tangent_mm=tangent,gain_mm=[b-a for a,b in tangent])
            row['normal'] = up
        row.update(out,axis=n)
        return out


def sector(samples):
    """Measure one short sector. samples=[(reference_pose, observed_xyz), ...] with matching world poses and points (m). Origin at pivot, +Z along axis, +X fixed to the reference, positive from +X to +Y. Returns each bearing, radius and height, adjacent signed increments and net degrees. Use the SAME identifiable mark, visibly advancing <180° per sample. Cannot detect hidden turns, contact or a changed landmark."""
    with _outcome('sector') as row:
        angles, radii, heights = [], [], []
        for frame, point in samples:
            x,y,z = pose(frame).inv().apply(point)
            radius = math.hypot(x,y)
            if not (1e-9<radius<math.inf and math.isfinite(z)):
                raise ValueError(f'radius {radius} m, height {z} m: refit a finite mark off the axis')
            angles.append(math.degrees(math.atan2(y,x)))
            radii.append(radius)
            heights.append(float(z))
        if len(angles)<2:
            raise ValueError(f'{len(angles)} samples: supply at least two measured frame/mark pairs')
        steps = [math.remainder(b-a,360.) for a,b in zip(angles,angles[1:])]
        if max(map(abs,steps))>=180.-1e-8:
            raise ValueError('ambiguous half-turn: match the same mark in closer observations')
        out = dict(bearing_deg=angles, radius_m=radii, height_m=heights, steps_deg=steps, net_deg=sum(steps))
        row.update(out)
        return out
