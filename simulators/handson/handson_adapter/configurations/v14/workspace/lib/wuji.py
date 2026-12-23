"""Wuji grasp seeds, tripod to fit a three-pad grip across either axis of a flat-sided part, pinch_pose for a shallow opposed entry, finger FK, straddle for finite sides, coverage around a feature, bands to check several pad heights together, reach to screen simultaneous contacts, sweep for intermediate link gaps, box_gaps, opposition under load, advance for measured pad travel and fit_contacts with wrist freedom and reach check. No commands."""
import math
from kinex import lib, pose
from kinex.lib.bimanual import _arm, _hand_point, _limits, _outcome

# Side, pitch, palm offset from grip center (in yaw frame), progressive joint targets.
# Seeds for FK adjustment, not a mapping from object size to a guaranteed grasp.
_SEEDS = {
    'tab': ('left',120,(-.092,.001,.1155),[
        [1.4,.07,.22,.12, .06,.085,.82,.49, .15,.04,.76,.4, .13,-.035,.68,.39, -.145,-.07,.33,.3],
        [1.4,.135,.22,.12, .06,.085,.82,.49, .15,.04,.76,.4, .13,-.035,.68,.39, -.145,-.07,.33,.3],
        [1.4,.18,.22,.12, .14,.085,.92,.49, .23,.04,.86,.4, .21,-.035,.78,.39, -.145,-.07,.33,.3],
        [1.4,.225,.22,.12, .195,.085,.92,.49, .285,.04,.86,.4, .265,-.035,.78,.39, -.145,-.07,.33,.3],
        [1.4,.322,.22,.12, .23,.085,.94,.49, .32,.04,.88,.4, .30,-.035,.8,.39, -.145,-.07,.33,.3]]),
    'rim': ('left',116,(-.075,.012,.114),[
        [.888,-.138,-.463,.631, .432,-.369,-.236,1.218, .446,-.073,-.045,.693, .446,.158,.006,.819, .859,.369,-.408,1.572],
        [.887,-.138,-.349,1.006, .558,-.338,.058,1.327, .613,-.052,-.042,1.102, .631,.093,-.020,1.175, .742,.217,.208,1.250]]),
    'shaft': ('right',115,(-.079,0,.118),[
        [1.59,-.132,.19,-.46, .49,.11,.51,.69, .63,-.015,.34,.67, .58,-.077,.36,.70, .48,-.115,.4,.64],
        [1.59,.14,.19,-.46, .72,.11,.5,.70, .85,-.015,.3,.62, .80,-.077,.31,.65, .70,-.115,.35,.60]]),
    'rod': ('left',96,(-.10909,0,.0718),[
        [1.18,-.135,.30,1.54, .46,-.15,.62,.64, .48,0,.58,.58, .42,.10,.54,.54, .32,.19,.5,.53],
        [1.11,.015,.35,1.09, .51,-.15,.73,.82, .61,0,.69,.76, .52,.10,.68,.76, .397,.19,.59,.69]]),
    'body': ('left',126,(-.079,-.004,.120),[
        [1.49,-.125,.22,.14, .02,.055,.55,.39, .06,0,.56,.4, -.03,-.06,.55,.4, -.145,-.165,.52,.39],
        [1.49,.06,.22,.14, .12,.055,.73,.41, .17,0,.71,.4, .08,-.06,.71,.4, -.08,-.165,.66,.42],
        [1.49,.23,.22,.14, .146,.055,.742,.41, .202,0,.73,.4, .13,-.06,.74,.4, .02,-.165,.71,.42]]),
    'wide': ('left',123,(-.083,-.005,.122),[
        [1.54,-.138,-.075,.03, .11,.157,.42,.31, .1,.09,.43,.32, .04,.015,.43,.29, -.08,.07,.18,.18],
        [1.59,-.08626,.107,.073, .08585,.157,.60293,.605, .06438,.092,.6424,.602, -.0215,.015,.58399,.64, -.13,-.08,.03,.05],
        [1.59,-.0387,.107,.073, .12275,.157,.66935,.605, .1021,.092,.708,.602, .0195,.015,.65205,.64, -.13,-.08,.03,.05]]),
    'round': ('left',117,(-.100,.006,.112),[
        [1.54,-.13,0,-.13]+[-.05,0,.35,.5]*4,
        [1.54,-.045,.04,-.12, .05,0,.65,.96, .025,0,.55,.82, .02,0,.55,.82, .13,-.085,.62,.8],
        [1.56,.165,.1,-.08, .095,0,.74,1.07, .06,0,.65,.98, .13,-.03,.71,1.04, .18,-.1,.67,.9]])
}


def seed(side, kind, center, yaw_deg):
    """Return (palm pose, [open, ..., close] joint lists) about grip center xyz in world m. Width along Rz(yaw) X, length along Rz(yaw) Y. 'tab' flat ~28 mm (five stages), 'shaft' slim handle, 'rod' ~35 mm, 'body' ~55 mm, 'wide' ~74 mm, 'round' ~80 mm, 'rim' radial around ~120 mm (center at intended fingertip plane). Opposite side mirrored as an estimate. ALWAYS inspect fingers(), adjust to scene and stage separately."""
    from scipy.spatial.transform import RigidTransform, Rotation
    with _outcome('seed') as row:
        _arm(side)
        original, pitch, offset, qs = _SEEDS[kind]
        sign = 1 if side == original else -1
        yaw = Rotation.from_euler('z', yaw_deg, degrees=True)
        point = yaw.apply([offset[0],sign*offset[1],offset[2]]) + center
        palm = RigidTransform.from_components(point, yaw * Rotation.from_euler('y', pitch, degrees=True))
        shapes = []
        for q in qs:
            copy = list(q)
            copy[5::4] = [sign*v for v in q[5::4]]
            shapes.append(copy)
        row.update(kind=kind, side=side, mirrored=sign < 0, palm=palm, stages=len(shapes))
        return palm, shapes


def tripod(side, section, size, *, offset=0., inset=.008, half_spread=.010, pitch_deg=132.5):
    """Dry alternative to a pin or wrap. Fit thumb vs index and middle on parallel sides, with free closure and predicted occupied hand distinct. section = world pose at section center at desired pad height; X thumb→partners, Y along sides, Z toward palm. size=(full width X, usable length Y), offset along Y, inset required from ends, half_spread from thumb station to each partner; metres. Return dict: palm (world pose), open, light and close (candidate free joint lists, rad), occupied (for clearance estimates ONLY), stations_m (Y values for workroom), end_spare_mm after inset. Not a sequence to send. Check shafts, other digits, support, arm, route, loaded working space and actual opposition separately. No motion."""
    from scipy.spatial.transform import Rotation
    with _outcome('tripod') as row:
        _arm(side)
        frame = pose(section)
        width,length = map(float,size)
        y,e,d,pitch = map(float,(offset,inset,half_spread,pitch_deg))
        if not frame.single or not all(math.isfinite(1000*v) for v in [*frame.translation,*frame.rotation.as_quat(),width,length,y,e,d,pitch]):
            raise ValueError('use one finite section pose, dimensions and station; lengths in m, pitch in degrees')
        if not (.020<=width<=.100 and 0<length and e>=0 and .009<=d<=.020 and 110<=pitch<=145):
            raise ValueError(f'width {width}, length {length}, inset {e}, half_spread {d}, pitch {pitch}: use 20–100 mm width, positive length, nonnegative inset, 9–20 mm half-spread, 110–145 degrees or fit_contacts directly')
        spare = length/2-abs(y)-d-e
        if spare < -1e-12:
            raise ValueError(f'end short by {-1000*spare:.3f} mm: reduce offset, swap axes or use fewer pads')
        _,shapes = seed(side,'wide',[0.,0.,0.],0.)
        initial = shapes[0][:12]+[-.15,0.,0.,0.]*2
        # Solve in the section frame. Lock a single palm through the whole comparison.
        p = tip_pose(side,initial,1,[-width/2-.013,y,0.],Rotation.from_euler('y',pitch,degrees=True))
        h = d if side=='left' else -d
        plan = dict(palm=frame*p,stations_m=[])
        row.update(side=side,palm=plan['palm'],size_m=[width,length],offset_m=y,pitch_deg=pitch)
        spans = {}
        for name,gap in [('open',.013),('occupied',.0095),('light',.004),('close',0.)]:
            a = width/2+gap
            goals = {1:[-a,y,0.],2:[a,y-h,0.],3:[a,y+h,0.]}
            _,q,err = fit_contacts(side,p,initial,goals)
            worst = max(math.hypot(*v) for v in err.values())
            if not worst<=.5:
                raise ValueError(f'{name} fit misses by {worst:.2f} mm: inspect reach_spare_mm, change pitch, spread or axis before planning a move')
            plan[name] = q
            stations = [goals[i][1]+float(err[i][1])/1000 for i in goals]
            plan['stations_m'].extend(stations)
            spare = min(spare,length/2-max(map(abs,stations))-e)
            spans[name] = float(2000*a+min(err[2][0],err[3][0])-err[1][0])
        if spare < -1e-12:
            raise ValueError(f'fitted pad misses end inset by {-1000*spare:.4f} mm: allow more end room for fit and drift')
        plan['end_spare_mm'] = max(0.,1000*spare)
        row.update(end_spare_mm=plan['end_spare_mm'],span_mm=spans,
                   review='Dry centers only. Check all links through entry, closure and work. Do not command occupied. Verify engagement before lifting.')
        return plan


def _links(model, side, q, frame):
    import numpy as np
    return np.array([[frame.apply(model.fk(q, f'{side}_finger{i}_{link}').translation)
                      for link in ('link1','link2','link3','link4','tip')] for i in range(1,6)])


def fingers(side, q, palm=None):
    """Return 5×5×3 array in metres. Thumb to little, link1..link4 then tip center; in palm frame unless a world palm pose is given. Measured q may differ from commands. Not pad surfaces or collision geometry."""
    import numpy as np
    with _outcome('fingers') as row:
        m = lib.kinematics.joint_model(side + '_hand')
        values = np.asarray(q,float).reshape(20).tolist()
        frame = pose(palm if palm is not None else [0,0,0,0,0,0,1])
        links = _links(m,side,values,frame)
        row.update(side=side, tips_m=links[:,4].tolist())
        return links


def bands(links, frame, limits):
    """Can one palm shift align several tip centers? links=fingers(side,q,P) in m. frame: pose of surface with Z along adjustment; limits={digit 1..5: (min_z,max_z)} in frame m for the required pads only. Returns local tip and preceding joint XYZ, individual and common allowed shifts (all mm, positive along Z). Lower > upper means translation alone cannot meet those bands with that shape. Compare planned vs measured; not surface clearance, force, IK or a move."""
    with _outcome('bands') as row:
        if not limits or not set(limits) <= {1,2,3,4,5}:
            raise ValueError('limits needs at least one digit, 1=thumb through 5=little')
        surface = pose(frame)
        if not surface.single or links.shape != (5,5,3):
            raise ValueError('supply one surface pose and one 5×5×3 fingers array')
        joints = (surface.inv().apply(links.reshape(25,3))*1000).reshape(5,5,3)
        if not all(map(math.isfinite,joints.ravel())):
            raise ValueError('nonfinite finger or frame: supply measured centers and frame')
        shifts = {}
        for i,(lo,hi) in limits.items():
            if not -math.inf < lo <= hi < math.inf:
                raise ValueError(f'digit {i}: supply ordered finite lower and upper heights in m')
            z = float(joints[i-1,4,2])
            shifts[i] = [1000*float(lo)-z,1000*float(hi)-z]
        out = dict(tips_mm=joints[:,4].tolist(), joint4_mm=joints[:,3].tolist(), shift_mm=shifts,
                   common_mm=[max(a for a,b in shifts.values()),min(b for a,b in shifts.values())])
        row.update(out)
        return out


def reach(links, patch, size=(0.,0.,0.)):
    """Which fingers could reach this patch at THIS palm? links=fingers(side,q,P) in m. patch=pose at center of allowed TIP-CENTER region (not surface), size=full local XYZ lengths, m, zeros for a point. Same parent frame. Returns lower bound on tip travel needed from this shape and optimistic chain spare in mm for digits 1..5 in order. Negative spare rules out the whole box for that tip at this palm, not other contacts. Nonnegative doesn't prove a joint fit, clearance or force. Recheck at the required work phase; no commands."""
    from numpy import asarray
    with _outcome('reach') as row:
        box = pose(patch)
        chain = asarray(links,float)
        dims = list(map(float,size))
        if not box.single or chain.shape!=(5,5,3) or len(dims)!=3:
            raise ValueError('need one patch pose, one 5×5×3 fingers array and three full lengths')
        if not all(x>=0 for x in dims) or not all(map(math.isfinite,[*dims,*chain.ravel(),*box.translation,*box.rotation.as_quat()])):
            raise ValueError('use finite measurements and nonnegative lengths in m')
        inv = box.inv()

        def distance(point):
            return math.hypot(*(max(0.,abs(x)-d/2) for x,d in zip(inv.apply(point),dims)))

        travel, spare = [], []
        for finger in chain:
            length = sum(math.dist(a,b) for a,b in zip(finger,finger[1:]))
            travel.append(1000*distance(finger[4]))
            spare.append(1000*(length-distance(finger[0])))
        if not all(map(math.isfinite,travel+spare)):
            raise ValueError('unrepresentable distance in mm; check finger and region scales')
        result = dict(tip_to_box_mm=travel, spare_mm=spare)
        row.update(result)
        return result


def straddle(frame, size, negative, positive, *, clearance=0., inset=0.):
    """Check two groups of opposed pad centers on a rectangular section. frame at section center, X from negative to positive side, Y along sides. size=(full X width, full Y length), negative and positive each 1..5 world XYZ centers, e.g. tips[:1], tips[1:3]. All inputs m. Returns mm in group order: local centers, outward face gaps, remaining Y end margins, signed Y bracket (negative = disjoint), X span of closest pair, and possible common X and Y shifts to leave at least clearance beyond each face and inset from both ends. Reversed interval = can't by translation alone. Shifts for open approach only; not for squeezing. Recheck heights, real section pose and all links. No pad model, contact verdict or motion."""
    with _outcome('straddle') as row:
        f = pose(frame)
        width,length = map(float,size)
        clearance,inset = float(clearance),float(inset)
        if not f.single or not (0<width<math.inf and 0<length<math.inf and
                                0<=clearance<math.inf and 0<=inset<math.inf):
            raise ValueError('one section pose, positive finite size and finite nonnegative clearances in m required')
        inv = f.inv()
        def local(points):
            pts = [list(map(float,p)) for p in points]
            if not 1<=len(pts)<=5 or any(len(p)!=3 or not all(map(math.isfinite,p)) for p in pts):
                raise ValueError('each side needs 1..5 finite XYZ pad centers in the parent frame')
            return [(inv.apply(p)*1000).tolist() for p in pts]
        a,b = local(negative),local(positive)
        left,right = max(p[0] for p in a),min(p[0] for p in b)
        ya,yb = [p[1] for p in a],[p[1] for p in b]
        wx,hy = width*500,length*500
        out = dict(local_mm=a+b, span_mm=right-left,
                   face_mm=[-p[0]-wx for p in a]+[p[0]-wx for p in b],
                   end_mm=[hy-abs(y) for y in ya+yb],
                   bracket_mm=min(max(ya)-min(yb),max(yb)-min(ya)),
                   x_shift_mm=[wx+1000*clearance-right,-wx-1000*clearance-left],
                   y_shift_mm=[-hy+1000*inset-min(ya+yb),hy-1000*inset-max(ya+yb)])
        if not all(map(math.isfinite,[out['span_mm'],out['bracket_mm'],*out['face_mm'],*out['end_mm'],
                                     *out['x_shift_mm'],*out['y_shift_mm'],*(x for p in a+b for x in p)])):
            raise ValueError('unrepresentable section coordinates; check units')
        row.update(negative_count=len(a),**out)
        return out


def coverage(frame, points):
    """Do the selected pads surround a feature in cross-section? frame = pose at feature center, Z along shaft/body; points = Nx3 link or tip centers in same parent frame, metres, e.g. fingers(side,q,palm)[:,4]. Returns local_mm (check Z overlap), radius_mm per point and signed margin_mm of axis inside projected XY convex hull (negative outside). crossings_mm gives Y,Z where chords from point 0 to subsequent points strictly cross X=0; orient +Y along the incoming push to check wrap depth. Check height and radius and repeat without distant digits. Not force, contact, containment or a requirement for pinches. No commands."""
    import numpy as np
    with _outcome('coverage') as row:
        f = pose(frame)
        p = np.asarray(points,float)
        if not f.single or len(p.shape)!=2 or p.shape[1]!=3 or not 1<=len(p)<=25:
            raise ValueError(f'one feature pose and 1..25 XYZ points required; received {p.shape}')
        local = f.inv().apply(p)*1000
        if not all(map(math.isfinite,local.ravel())):
            raise ValueError('nonfinite local coordinates; check feature frame and measured positions')
        xy = [(float(x),float(y)) for x,y,z in local]
        # Minimum support over unit directions. Extremum on a single
        # vertex, or an edge normal at a change of supporting vertex.
        normals = [(1.,0.)]
        for i,(x,y) in enumerate(xy):
            normals.append((-x,-y))
            for u,v in xy[:i]:
                normals.extend([(v-y,x-u),(y-v,u-x)])
        margin = min(max(a*x+b*y for x,y in xy)/math.hypot(a,b)
                     for a,b in normals if a or b)
        # Which opposed pairs actually reach behind the axis? Strict crossings
        # only. A small change of the assumed axis can change both sign and set.
        a,b,c = local[0]
        crossings = []
        for i,(x,y,z) in enumerate(local[1:],1):
            if a*x < 0:
                t = float(a/(a-x))
                crossings.append(dict(pair=[0,i], y=float(b+t*(y-b)), z=float(c+t*(z-c))))
        result = dict(local_mm=local.tolist(), radius_mm=[math.hypot(x,y) for x,y in xy],
                      margin_mm=margin, crossings_mm=crossings)
        row.update(result)
        return result


def opposition(side, held, current, free, *, pairs=((1,2),(1,3),(1,4),(1,5))):
    """Compare fingertip spans AND vectors in palm axes. Supply 20 hand angles each (rad): held = measured at verified lift, current = measured now, free = nominal unloaded closure target. pairs are directed (1 thumb..5 little), e.g. [(2,3)] for index→middle. Returns list of mm measurements; span_change_mm is signed and transverse_mm is perpendicular to the held vector (undefined for coincident tips). Compare against the last pair as well as the original hold, with image marks. Same closure only; neither force nor contact detection. No motion."""
    with _outcome('opposition') as row:
        _arm(side)
        pairs = list(pairs)
        if not pairs or any(i==j or i not in range(1,6) or j not in range(1,6) for i,j in pairs):
            raise ValueError(f'pairs={pairs}; give at least one pair of two distinct digit numbers 1..5')
        m = lib.kinematics.joint_model(side+'_hand')
        def tips(q):
            q = list(map(float,q))
            if len(q)!=20 or not all(map(math.isfinite,q)):
                raise ValueError(f'{side} hand {q}; supply 20 finite angles per posture in model order, radians')
            return {i:m.fk(q,f'{side}_finger{i}_tip').translation for i in {d for pair in pairs for d in pair}}
        samples = [tips(q) for q in (held,current,free)]
        result = []
        for i,j in pairs:
            a,b,c = [(t[j]-t[i])*1000 for t in samples]
            length = math.hypot(*a)
            transverse = None if length<1e-9 else math.hypot(*(b-a*((a@b)/length**2)))
            result.append(dict(pair=[i,j], held_mm=length, now_mm=math.hypot(*b),
                               free_mm=math.hypot(*c), now_vector_mm=b.tolist(), vector_change_mm=math.dist(a,b),
                               span_change_mm=math.hypot(*b)-length, transverse_mm=transverse))
        row.update(side=side, spans=result)
        return result


def advance(side, digit, before, after, axis, *, frames=None, distal=1.):
    """Decompose signed travel along a press, push or pull. digit=1 thumb..5 little. distal: fraction from link4 origin (0) to tip center (1, default); compare 0.5 if the contact station is uncertain. before, after each (measured world palm pose, 20 measured hand angles in rad). Optional frames=(reference_before, reference_after) world poses of the same housing or support. axis in that reference, else world. Returns mm: palm contribution carrying the OLD finger posture, finger change at the NEW palm, net along axis and transverse distance. Their timing isn't determined. A tip can move without moving the part. No commands."""
    import operator
    import numpy as np
    with _outcome('advance') as row:
        _arm(side)
        digit = operator.index(digit)
        d = np.asarray(axis,float).reshape(3)
        n = math.hypot(*d)
        if digit not in range(1,6) or not 1e-9 < n < math.inf:
            raise ValueError(f'digit {digit}, axis norm {n}; give a digit 1..5 and finite nonzero forward direction')
        d = d/n
        fraction = float(distal)
        if not 0<=fraction<=1:
            raise ValueError(f'distal={fraction}; use the same station from 0 to 1 at both readings')
        model = lib.kinematics.joint_model(side+'_hand')
        def sample(pair):
            p,angles = pair
            q = list(map(float,angles))
            if len(q)!=20 or not all(map(math.isfinite,q)):
                raise ValueError(f'{side}: need 20 finite measured angles in model order, got {q}')
            x = model.fk(q,model.tips[digit-1]).translation
            if fraction!=1:
                base = model.fk(q,f'{side}_finger{digit}_link4').translation
                x = base+(x-base)*fraction
            return pose(p),x
        p,x = sample(before)
        q,y = sample(after)
        if frames is not None:
            a,b = frames
            p,q = pose(a).inv()*p,pose(b).inv()*q
        if not p.single or not q.single:
            raise ValueError('use one measured palm and reference pose per sample, not batches')
        start,carried,end = p.apply(x),q.apply(x),q.apply(y)
        if not all(map(math.isfinite,[*start,*carried,*end])):
            raise ValueError('nonfinite fingertip position; check palm and reference fits')
        net = float((end-start)@d)
        result = dict(palm_mm=1000*float((carried-start)@d), finger_mm=1000*float((end-carried)@d),
                      net_mm=1000*net, transverse_mm=1000*math.hypot(*(end-start-d*net)))
        row.update(result, side=side, digit=digit, relative=frames is not None, distal=fraction)
        return result


def sweep(side, start, goal, *, steps=20, spheres=()):
    """Screen a move, including the initial viewing move. start=(measured world palm pose, measured hand q), goal=(palm, q); 20 angles in model order, radians. Linear translation and joints, shortest rotation, steps+1 samples. Optional spheres=[(center_xyz, radius), ...] in world m. Returns (array of shape (steps+1,5,5,3) for box_gaps, closest centerline-to-sphere readings in input order). Use links,gaps=sweep(...); heights_m=links[...,2]. Digit and link from 1; link 4 ends at tip. Gap in mm excludes skin. For via paths check each segment. No palm/arm check, dynamics or motion guarantee. Check lagging shapes and verify each actual move. No commands."""
    import operator
    import numpy as np
    from scipy.spatial.transform import RigidTransform, Rotation
    with _outcome('sweep') as row:
        _arm(side)
        steps = operator.index(steps)
        if not 2 <= steps <= 200:
            raise ValueError(f'{steps} intervals: use 2..200 per segment; subdivide long moves')
        a,b = pose(start[0]),pose(goal[0])
        u,v = (np.asarray(x[1],float).reshape(-1) for x in (start,goal))
        for p,q in ((a,u),(b,v)):
            if not p.single or len(q)!=20 or not all(map(math.isfinite,[*q,*p.translation,*p.rotation.as_quat()])):
                raise ValueError(f'{side}: got single={p.single}, q length {len(q)}; use one finite palm and 20 finite hand angles at each end')
        targets = [(np.asarray(c,float).reshape(3),float(r)) for c,r in spheres]
        for center,radius in targets:
            if not math.isfinite(math.hypot(*center)) or not 0 <= radius < math.inf:
                raise ValueError(f'sphere {center}, r={radius}; supply finite center and nonnegative radius in metres')
        m = lib.kinematics.joint_model(side+'_hand')
        turn = (b.rotation*a.rotation.inv()).as_rotvec()
        samples = []
        for k in range(steps+1):
            t = k/steps
            p = RigidTransform.from_components(a.translation*(1-t)+b.translation*t,
                    Rotation.from_rotvec(turn*t)*a.rotation)
            samples.append(_links(m,side,(u*(1-t)+v*t).tolist(),p))
        gaps = []
        for center,radius in targets:
            best = (math.inf,)
            for k,links in enumerate(samples):
                for i,chain in enumerate(links,1):
                    for j,(x,y) in enumerate(zip(chain,chain[1:]),1):
                        d = y-x
                        t = min(1.,max(0.,float((center-x)@d)/max(float(d@d),1e-24)))
                        best = min(best,(math.dist(center,x+d*t)-radius,k,i,j))
            g,k,i,j = best
            gaps.append(dict(gap_mm=1000*g, sample=k, fraction=k/steps, digit=i, link=j))
        row.update(side=side, intervals=steps, spheres=gaps,
                   review='Nominal finger centerlines only. Allow for skin, tracking and unseen motion; separate retreat, turn and shaping if close.')
        return np.asarray(samples,float),gaps


def box_gaps(samples, box, size):
    """Review nearby obstacles. samples: sequence of fingers() arrays along an approach, sweep or opening. box: center pose in the same frame. size: three full lengths in metres along box axes. Return minimum centerline gap in metres per digit (thumb first), sampling each link at 21 points. Log first closest sample (from 0), link (from 1, 4 ends at tip) and fraction along it. Static box; no skin, palm or time interpolation. Not a collision test."""
    with _outcome('box_gaps') as row:
        inv = pose(box).inv()
        samples = list(samples)
        if not samples or len(size) != 3 or not all(0 < x < math.inf for x in size):
            raise ValueError(f'{len(samples)} samples, size {size}; supply hand samples and three positive box lengths in m')
        half = [x/2 for x in size]
        best = [math.inf]*5
        at,link,fraction = [None]*5,[None]*5,[None]*5
        for t, links in enumerate(samples):
            chains = inv.apply(links.reshape(25,3)).reshape(5,5,3)
            if not all(map(math.isfinite,chains.ravel())):
                raise ValueError(f'nonfinite link or box at sample {t}; check measured hand and obstacle frame')
            for i, chain in enumerate(chains):
                for k,(start, end) in enumerate(zip(chain, chain[1:]),1):
                    stride = (end - start)/20
                    for j in range(21):
                        point = start + stride*j
                        gap = math.hypot(*(max(abs(x)-r,0.) for x,r in zip(point,half)))
                        if gap < best[i]:
                            best[i], at[i], link[i], fraction[i] = gap, t, k, j/20
        row.update(gaps_mm=[round(1000*g,2) for g in best], closest_sample=at,
                   closest_link=link, fraction_on_link=fraction)
        return best


def tip_pose(side, q, digit, xyz, rotation):
    """Return palm pose for a nominal single fingertip center at world xyz (m) with fixed palm rotation (scipy Rotation). digit=1 thumb..5 little. Offset outward for pad thickness; check all other links."""
    from scipy.spatial.transform import RigidTransform
    with _outcome('tip_pose') as row:
        m = lib.kinematics.joint_model(side + '_hand')
        if digit not in range(1,6):
            raise ValueError(f'got digit {digit}; use 1..5')
        tip = m.fk(_hand_point(m,q),m.tips[digit-1]).translation
        p = RigidTransform.from_components(-rotation.apply(tip)+xyz,rotation)
        row.update(digit=digit, palm=p)
        return p


def pinch_pose(side, q, yaw_deg, goals):
    """Generate an alternative entry palm for a shallow pinch. q=20 open joints (rad); goals={1:thumb_xyz, 2:index_xyz, ...} desired open tip centers (world m). Include only opposing pads. Rz(yaw_deg) X points from thumb toward fingers. Choose pitch to match thumb→mean opposing chord inclination, anchor thumb exactly. Return (palm, pitch_deg, residuals_mm_by_digit). Does NOT fit span, fingers, clearance or approach. Compare fit_contacts at original and proposed palms for both open and closed stations. No motion."""
    from scipy.spatial.transform import RigidTransform, Rotation
    with _outcome('pinch_pose') as row:
        other = sorted(set(goals)-{1})
        if 1 not in goals or not other or not set(other)<={2,3,4,5}:
            raise ValueError('need thumb 1 and one or more opposing digits 2..5')
        if not math.isfinite(yaw_deg) or any(len(p)!=3 or not all(map(math.isfinite,p)) for p in goals.values()):
            raise ValueError('use finite yaw degrees and world XYZ centers in m')
        _arm(side)
        m = lib.kinematics.joint_model(side + '_hand')
        angles = _hand_point(m,q)
        local = {i:m.fk(angles,m.tips[i-1]).translation for i in goals}
        yaw = Rotation.from_euler('z',yaw_deg,degrees=True)

        def chord(points):
            return [sum(points[i][k]-points[1][k] for i in other)/len(other) for k in range(3)]

        x,_,z = chord(local)
        u,_,w = yaw.inv().apply(chord(goals))
        if not all(map(math.isfinite,(x,z,u,w))) or math.hypot(x,z)<=1e-6 or u<=1e-6:
            raise ValueError('need distinct projected centers; direct yaw X from thumb to opposing pads')
        pitch = math.remainder(math.atan2(z,x)-math.atan2(w,u),2*math.pi)
        rot = yaw*Rotation.from_euler('y',pitch)
        p = RigidTransform.from_components(-rot.apply(local[1])+goals[1],rot)
        err = {i:((p.apply(point)-goals[i])*1000).tolist() for i,point in local.items()}
        if not all(math.isfinite(v) for xyz in err.values() for v in xyz):
            raise ValueError('unrepresentable fingertip offsets; check units and center coordinates')
        row.update(side=side, palm=p, pitch_deg=math.degrees(pitch), residual_mm=err)
        return p,math.degrees(pitch),err


def fit_contacts(side, palm, q, goals, *, weights=(1,1,1), freedom=(0,0,0,0,0,0)):
    """Bounded least-squares plan for fingertip centers. World palm pose, feasible 20-rad seed q, goals={digit 1..5: world XYZ m}. weights for XYZ. Optional freedom=(dx,dy,dz,rx,ry,rz) limits symmetric wrist changes in world metres and rad (0 locks an axis). Return (palm, q, residuals_mm_by_digit); log reach_spare_mm at fitted palm = sum of finger links minus base-to-goal distance (negative rules out that tip center at this palm; positive does not imply feasibility). Check residuals, shafts, IK and path before use. No motion."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import RigidTransform, Rotation
    with _outcome('fit_contacts') as row:
        m = lib.kinematics.joint_model(side + '_hand')
        start = _hand_point(m,q)
        base = pose(palm)
        if not goals or not set(goals) <= {1,2,3,4,5}:
            raise ValueError(f'expected target digits 1..5; got {list(goals)}')
        if len(freedom)!=6 or any(not 0<=x<math.inf for x in freedom):
            raise ValueError(f'need six finite nonnegative wrist limits; got {freedom}')
        active = [4*(i-1)+j for i in goals for j in range(4)]
        free = [j for j,d in enumerate(freedom) if d>0]
        bounds = [_limits(m)[j] for j in active] + [(-freedom[j],freedom[j]) for j in free]
        x0 = [start[j] for j in active] + [0.]*len(free)

        def evaluate(x):
            values, delta = start.copy(), [0.]*6
            for j,v in zip(active,x):
                values[j] = float(v)
            for j,v in zip(free,x[len(active):]):
                delta[j] = float(v)
            p = RigidTransform.from_components(base.translation + delta[:3],
                    Rotation.from_rotvec(delta[3:]) * base.rotation)
            errors = {i:(p.apply(m.fk(values, m.tips[i-1]).translation)-xyz)*1000 for i,xyz in goals.items()}
            return p,values,errors

        regularizer = [1.]*len(active) + [(40.,40.,40.,4.,4.,4.)[j] for j in free]

        def loss(x):
            err = evaluate(x)[2]
            return [v*w for d in err.values() for v,w in zip(d,weights,strict=True)] + [
                (v-u)*r for v,u,r in zip(x,x0,regularizer)]

        result = least_squares(loss, x0, bounds=tuple(zip(*bounds)), max_nfev=55)
        p,values,err = evaluate(result.x)
        links = _links(m,side,values,p)
        spare = {}
        for i,xyz in goals.items():
            chain = links[i-1]
            length = sum(math.dist(a,b) for a,b in zip(chain,chain[1:]))
            spare[i] = round(1000*(length-math.dist(chain[0],xyz)),2)
        row.update(side=side, converged=bool(result.success), worst_mm=max(math.hypot(*v) for v in err.values()),
                   reach_spare_mm=spare)
        return p,values,err
