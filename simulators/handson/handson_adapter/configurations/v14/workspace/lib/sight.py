"""Metric RGB survey: view now or saved from camera pose, line, plane, bearings for motion vs settling, rectify a plane to scale, triangulate, baseline for stereo sensitivity to pick error or rigid carry, edge_axis for straight lines without matching endpoints, pose and full/partial outline fits. ride compares wrist images for pickup vs planted, fit flags extrapolated picks, recheck tests predictions against fresh picks, shift compares one patch, shifts cross-checks re-picked marks at two scales; stroke checks visibility and travel on a known line. circular fits spheres or circles of known normal; ring_pose estimates plane and radius together."""
import math
from kinex import device, pose
from kinex.lib.bimanual import _mount, _outcome, _palm


class _View:
    def __init__(self, camera, origin):
        import numpy as np
        self.pose = origin
        c = device(camera).profile['color']
        self.camera = camera
        self.width, self.height = c['width'], c['height']
        k = c['projection']
        self.K = np.array([[k['fx'],0,k['cx']], [0,k['fy'],k['cy']], [0,0,1]], float)
        self.D = np.array([c['distortion'].get(i,0.) for i in ('k1','k2','p1','p2','k3')])

    def ray(self, uv):
        """One pixel (column,row) to direction, not normalized."""
        import cv2, numpy as np
        pixel = np.asarray(uv, float)
        if len(pixel.ravel()) != 2:
            raise ValueError(f'expected ONE (column,row), received shape {pixel.shape}; loop over pairs, e.g. [triangulate(a,p,b,q) for p,q in zip(left,right,strict=True)]')
        pixel = pixel.reshape(1,1,2)
        xy = cv2.undistortPoints(pixel, self.K, self.D).ravel()
        return self.pose.rotation.apply([*xy,1.])

    def pixels(self, points):
        """Points (N,3) in this view's reference frame to (N,2) pixels. Supply positive optical depth."""
        import cv2, numpy as np
        optical = self.pose.inv().apply(np.asarray(points, float).reshape(-1,3))
        # SciPy can return a strided view even for contiguous XYZ input.
        batch = np.ascontiguousarray(optical, dtype=float)
        return cv2.projectPoints(batch, np.zeros(3), np.zeros(3), self.K, self.D)[0].reshape(-1,2)


def saved(camera, camera_pose):
    """Rebuild a sight view for a previous image. camera='head', 'left' or 'right'. camera_pose=that view's pose (transform or [x,y,z,qx,qy,qz,qw], m), NOT a palm. Uses profile intrinsics. No wait, no read of current pose. For stereo across time, both poses must refer to one frame where the landmark stayed fixed; check for slip. Returns a new view, not an image."""
    with _outcome('saved') as row:
        if camera not in ('left','right','head'):
            raise ValueError('use head, left or right and its saved optical pose')
        p = pose(camera_pose)
        if not p.single or not all(map(math.isfinite,[*p.translation,*p.rotation.as_quat()])):
            raise ValueError('use one finite optical pose at exposure time')
        result = _View(camera+'_camera',p)
        row.update(camera=camera,pose=p)
        return result


async def view(camera='head', relative_to=None):
    """Snapshot 'head', 'left' or 'right' geometry without waiting. Returns v with v.pose (camera in world), v.ray(uv) (3-vector ONLY), v.pixels(Nx3), v.K, v.D. Use o,d = v.pose.translation, v.ray(uv). Set relative_to=measured world palm for palm coordinates. Recreate from camera pose later with saved(camera,v.pose)."""
    with _outcome('view') as row:
        name = camera + '_camera'
        p = _mount(name)
        if camera != 'head':
            p = await _palm(camera) * p
        if relative_to is not None:
            p = pose(relative_to).inv() * p
        result = _View(name, p)
        row.update(camera=camera, pose=p)
        return result


def line(v, uv):
    """Return (origin_m, unit_direction) for pixel (column,row) in a sight view's frame. Unlike v.ray(uv), this returns TWO vectors. A line of sight alone does not give range."""
    with _outcome('line') as row:
        o, d = v.pose.translation, v.ray(uv)
        n = math.hypot(*d)
        if not 0 < n < math.inf:
            raise ValueError(f'ray length {n} at {uv}; check pixel coordinates and view')
        _review_pixels(row, [(v,[uv])])
        row.update(origin_m=o.tolist(), direction=(d/n).tolist())
        return o, d/n


def bearings(v, before, after, *, error_px=2.):
    """Did separated marks move horizontally, not just settle? ONE fixed sight view v in world axes; before,after matching lists of original (column,row) pixels. Returns small signed XY bearing changes from +X toward +Y (mrad) and [low,high] varying each pick independently by ±error_px (center and corners; sensitivity, not bounds). Pure Z motion keeps bearing. Zero can hide radial travel. Not valid for a moving camera, changing silhouette points or rays near vertical. No commands."""
    with _outcome('bearings') as row:
        e = float(error_px)
        if len(before)==0 or len(before)!=len(after) or not 0<=e<math.inf:
            raise ValueError('use matched, nonempty pixel lists and nonnegative finite error_px')

        def angles(uv):
            u,w = map(float,uv)
            result = []
            for i,j in ((0,0),(-e,-e),(-e,e),(e,-e),(e,e)):
                x,y,z = v.ray([u+i,w+j])
                if not 1e-8<math.hypot(x,y)<math.inf:
                    raise ValueError(f'undefined bearing near {uv}: check pixels and use a less vertical view')
                result.append(math.atan2(y,x))
            return result

        nominal, sensitivity = [],[]
        for old,new in zip(before,after):
            a,b = angles(old),angles(new)
            test = [1000*math.remainder(y-x,2*math.pi) for x in a for y in b]
            if max(test)-min(test)>1000*math.pi:
                raise ValueError('ambiguous change: use a shorter visible interval and avoid near-vertical rays')
            nominal.append(test[0])
            sensitivity.append([min(test),max(test)])
        out = dict(change_mrad=nominal, range_mrad=sensitivity)
        row.update(out,error_px=e)
        return out


def plane(v, uv, z):
    """One (u,v) at KNOWN surface z in metres in the view's frame. Return xyz. For several picks use [plane(v,p,z) for p in picks]. Not valid for an unknown height."""
    with _outcome('plane') as row:
        o, d = v.pose.translation, v.ray(uv)
        _review_pixels(row, [(v,[uv])])
        if (z-o[2])*d[2] <= 0:
            raise ValueError(f'ray dz={d[2]} from z={o[2]} misses plane z={z}; check camera, height and frame')
        xyz = o + d*((z-o[2])/d[2])
        row['xyz'] = xyz
        return xyz


def triangulate(a, uv, b, other_uv, *, max_gap=None):
    """ONE (column,row) in each view. For batches use [triangulate(a,p,b,q) for p,q in zip(picks_a,picks_b,strict=True)]. Closest points on two rays in one frame. Return (midpoint_xyz, ray_gap_m). Set max_gap (metres) from required precision to reject mismatches. Inspect crossing angle, outside (off-image inputs, not measured) and other landmarks; tiny gap alone isn't sufficient."""
    with _outcome('triangulate') as row:
        u, v = a.ray(uv), b.ray(other_uv)
        _review_pixels(row, [(a,[uv]),(b,[other_uv])])
        point,gap,angle = _pair(a.pose,u,b.pose,v)
        row.update(gap_m=gap, angle_deg=angle)
        if max_gap is not None and gap > max_gap:
            raise ValueError(f'rays miss by {gap:.5f} m > {max_gap}; rematch the same physical corner or get a third view')
        row['xyz'] = point
        return point, gap


def _pair(first, u, second, v):
    u, v = u/math.hypot(*u), v/math.hypot(*v)
    dot = float(u @ v)
    det = 1 - dot*dot
    if not det >= 1e-8:
        raise ValueError(f'rays nearly parallel (sin²={det}); use a wider baseline')
    w = second.translation - first.translation
    x = ((u @ w) - dot*(v @ w))/det
    y = dot*x - (v @ w)
    if not min(x,y)>0:
        raise ValueError(f'negative depth: ranges {x},{y} m; check view order and matches')
    p, q = first.translation + u*x, second.translation + v*y
    return (p+q)/2, math.dist(p,q), math.degrees(math.acos(abs(dot)))


def baseline(a, uv, b, other_uv, *, error_px=1., carry=None):
    """How much could a stereo point move under re-picking? Two world views, one visible (column,row) each. For an unchanged rigid ride ONLY, carry=(measured carrier pose at a, at b); then reports point at b. Otherwise assume stationary landmark. Test center and ±error_px corners independently in each image. Reject clipped or degenerate samples. Return xyz (m), nominal gap_m, angle_deg, max_change_mm and component shifts min_mm/max_mm over sampled pairs. Not confidence bounds: verify rigidity and matches with a third view or independent marks. No motion."""
    with _outcome('baseline') as row:
        e = float(error_px)
        if not 0<=e<math.inf:
            raise ValueError('need finite nonnegative error_px')
        first = a.pose
        if carry is not None:
            old,new = map(pose,carry)
            first = new * old.inv() * first
        def rays(view,point,optical):
            u,v = map(float,point)
            for dx,dy in ((0,0),(-e,-e),(-e,e),(e,-e),(e,e)):
                pick = (u+dx,v+dy)
                if not _inside(view,pick):
                    raise ValueError(f'off-image sample {pick}; check crop, scale and visibility')
                yield optical.rotation.apply(view.pose.rotation.inv().apply(view.ray(pick)))
        left,right = list(rays(a,uv,first)),list(rays(b,other_uv,b.pose))
        pairs = [_pair(first,u,b.pose,v) for u in left for v in right]
        p,g,angle = pairs[0]
        delta = [(q-p)*1000 for q,_,_ in pairs]
        change = max(math.hypot(*d) for d in delta)
        result = dict(xyz=p, gap_m=g, angle_deg=angle, max_change_mm=change,
                      min_mm=list(map(min,zip(*delta))), max_mm=list(map(max,zip(*delta))))
        row.update(result, carried=carry is not None, error_px=e)
        return result


def edge_axis(a, pair, b, other_pair):
    """3D direction of one straight edge or centerline in a common frame. Give two different sight views of the same instant, two [column,row] picks per view in the SAME physical direction. Stations need not correspond. Do not mix silhouettes, fitted axes or sides. Returns unit (list), image spans, acute angle between sight planes, sampled points per view in m (not physical ends), and worst unsigned change in deg perturbing one coordinate by ±1 px (None if singular). Small crossing angle, short spans and end-on views can give gross error. No length, roll or contact inference."""
    import numpy as np
    with _outcome('edge_axis') as row:
        pairs = [np.asarray(p,float) for p in (pair,other_pair)]
        if any(p.shape!=(2,2) or not all(map(math.isfinite,p.ravel())) for p in pairs):
            raise ValueError('use two finite pixel pairs per view, e.g. [[u0,v0],[u1,v1]]')
        def normal(u,v):
            x = np.cross(u,v)
            n = math.hypot(*x)
            if not 1e-8<n<math.inf:
                raise ValueError('degenerate edge or nearly parallel sight planes; use a longer span or crossing view')
            return x/n
        rays = [[v.ray(p) for p in ps] for v,ps in zip((a,b),pairs)]
        u,v = [normal(*r) for r in rays]
        axis = normal(u,v)
        def project(r,origin,other,n):
            pts = []
            for d in r:
                dot = float(d@n)
                if abs(dot)<1e-8 or not 0<(z:=float((other-origin)@n)/dot)<math.inf:
                    raise ValueError('edge projection has no positive depth; check views, frame and same physical line')
                pts.append(origin+z*d)
            return pts
        p,q = a.pose.translation,b.pose.translation
        points = [project(rays[0],p,q,v),project(rays[1],q,p,u)]
        first,second = [float((y-x)@axis) for x,y in points]
        if first*second<=0:
            raise ValueError('inconsistent order: pick the SAME physical direction in both views')
        axis = axis if first>0 else -axis
        def sensitivity():
            worst = 0.
            for view,ps,r,n in zip((a,b),pairs,rays,(v,u)):
                for i in (0,1):
                    for step in ([1,0],[-1,0],[0,1],[0,-1]):
                        try:
                            alt = normal(normal(view.ray(ps[i]+step),r[1-i]),n)
                        except ValueError:
                            return None
                        worst = max(worst,math.degrees(math.acos(min(1.,abs(float(axis@alt))))))
            return worst
        result = dict(unit=axis.tolist(), span_px=[math.dist(*ps) for ps in pairs],
                      cross_deg=math.degrees(math.acos(min(1.,abs(float(u@v))))),
                      points_m=[[p.tolist() for p in line] for line in points], jitter_deg=sensitivity())
        row.update(result)
        return result


def _inside(view, uv):
    u,v = uv
    return 0 <= u < view.width and 0 <= v < view.height


def _review_pixels(row, groups):
    # Don't forbid intentionally extrapolated rays, but flag them before a
    # good residual or stereo gap can be mistaken for observation.
    import numpy as np
    unknown = [i for i,(v,_) in enumerate(groups) if not hasattr(v,'width') or not hasattr(v,'height')]
    if unknown:
        row['unchecked_view_size'] = unknown
    off = [[i,j] for i,(v,picks) in enumerate(groups) if i not in unknown
           for j,p in enumerate(picks) if not _inside(v,np.asarray(p,float).reshape(2))]
    if off:
        row.update(outside=off, review='Off-image inputs included [view,point] from zero: extrapolation, NOT observation. Recheck visible subsets or change view.')


def ride(before, after, picks, observed, heights, *, support=None):
    """Did a mark follow this wrist or stay on its support? Two WORLD views of the SAME wrist at exposure times. picks, observed: matched Nx2 (column,row); heights: N initial world Z in m from stereo or a depth hypothesis. Optional support=(old,new) measured world poses if the support moved. Returns per-mark wrist_miss_px, support_miss_px and prediction separation_px. Repeat over height uncertainty. Use actual material points, not silhouettes that change with view. Both poor or predictions too close means unresolved. Not a lift or grip verdict."""
    with _outcome('ride') as row:
        if before.camera != after.camera or before.camera not in ('left_camera','right_camera'):
            raise ValueError('need the same moving wrist camera at both exposures')
        if not (len(picks)==len(observed)==len(heights)>0):
            raise ValueError('need matching nonempty pixel lists and one world height per mark')
        old = []
        for p,q,z in zip(picks,observed,heights):
            if not _inside(before,p) or not _inside(after,q):
                raise ValueError(f'outside the image: {p} or {q}; omit hidden marks')
            ray = before.ray(p)
            if abs(ray[2]) < 1e-8:
                raise ValueError('grazing height plane; get depth from another view')
            t = (z-before.pose.translation[2])/ray[2]
            if not 0<t<math.inf:
                raise ValueError('need finite positive range to initial mark; check height and units')
            old.append(before.pose.translation + t*ray)
        planted = old
        if support is not None:
            a,b = map(pose,support)
            if not a.single or not b.single:
                raise ValueError('need one support frame at each exposure')
            planted = (b*a.inv()).apply(old)
        if not all(0<after.pose.inv().apply(x)[2]<math.inf for x in planted):
            raise ValueError('support prediction behind camera; recheck poses and height')
        projected = after.pixels(planted)
        if not all(map(math.isfinite,projected.ravel())):
            raise ValueError('nonfinite projection; check registration')
        result = dict(support_px=projected.tolist(),
                      wrist_miss_px=[math.dist(p,q) for p,q in zip(picks,observed)],
                      support_miss_px=[math.dist(p,q) for p,q in zip(projected,observed)],
                      separation_px=[math.dist(p,q) for p,q in zip(projected,picks)])
        row.update(result)
        return result


def recheck(v, observed, predicted, *, alternative=None):
    """Test a rigid carry, alignment or stationary neighbor in one CURRENT view. observed = independent Nx2 (column,row) image picks. predicted = matching Nx3 in metres in v's frame, e.g. (Q*P.inv()).apply(old_marks) for measured palms P→Q. Optionally alternative = matching Nx3 from plan or no motion. Returns projected_px, error_px (pick minus prediction), miss_px per mark; also alt_miss_px and separation_px if supplied. Repeat in another view, compare to picking uncertainty. No motion or verdict."""
    import numpy as np
    with _outcome('recheck') as row:
        pick = np.asarray(observed,float)
        if len(pick.shape)!=2 or pick.shape[1]!=2 or not len(pick) or not all(map(math.isfinite,pick.ravel())):
            raise ValueError(f'expected finite Nx2 independent image picks, e.g. [[u,v]], received {pick.shape}')
        def project(points):
            p = np.asarray(points,float)
            if p.shape!=(len(pick),3):
                raise ValueError(f'for {len(pick)} picks use matching Nx3 points in metres, received {p.shape}')
            if not all(0<z<math.inf for z in v.pose.inv().apply(p)[:,2]):
                raise ValueError('prediction outside positive depth; check units and frame')
            uv = v.pixels(p)
            if not all(map(math.isfinite,uv.ravel())):
                raise ValueError('nonfinite projection; check picks, predictions and view')
            return uv
        def distances(a,b):
            return [math.dist(x,y) for x,y in zip(a,b)]
        uv = project(predicted)
        _review_pixels(row, [(v,pick)])
        result = dict(projected_px=uv.tolist(), error_px=(pick-uv).tolist(), miss_px=distances(pick,uv))
        if alternative is not None:
            alt = project(alternative)
            result.update(alt_miss_px=distances(pick,alt), separation_px=distances(uv,alt))
        row.update(result)
        return result


def rectify(v, rgb, origin, column, row_step, shape):
    """Make a metric face-on RGB map. v=view at capture, rgb=image_array(image); origin=XYZ at top left in v's frame, column and row_step=XYZ increments per pixel right and down, all metres. shape=(height,width). Returns (RGB map, source_uv[height,width,2]); off-image padding is black. Check source bounds and occlusion. Example: column=[.001,0,0], row_step=[0,-.001,0] gives X right, Y up at 1 mm/px. Valid only ON that plane. Use separate maps for different heights. No device I/O."""
    import cv2, numpy as np, operator
    with _outcome('rectify') as row:
        h,w = map(operator.index,shape)
        if min(h,w)<2 or max(h,w)>4096 or h*w>2_000_000:
            raise ValueError(f'map {h}x{w}; choose 2..4096 per axis and at most 2 million pixels per crop')
        if getattr(rgb,'shape',())[2:]!=(3,) or str(rgb.dtype)!='uint8':
            raise ValueError('use uint8 HxWx3 RGB from lib.images.image_array on one image, not a message or (image,depth)')
        o,dx,dy = (np.asarray(p,float).reshape(3) for p in (origin,column,row_step))
        area = math.hypot(*np.cross(dx,dy))
        if not 0 < area < math.inf:
            raise ValueError(f'pixel area {area} m²; choose finite, nonparallel column and row steps')
        corners = [o, o+dx*(w-1), o+dy*(h-1), o+dx*(w-1)+dy*(h-1)]
        depths = v.pose.inv().apply(corners)[:,2]
        if not all(0 < z < math.inf for z in depths):
            raise ValueError(f'depths {depths} m; check frame, units and crop to points in front of camera')
        yy,xx = np.indices((h,w))
        xyz = np.column_stack((xx.ravel(),yy.ravel(),np.ones(h*w))) @ np.array([dx,dy,o])
        uv = v.pixels(xyz).reshape(h,w,2).astype('float32')
        image = cv2.remap(rgb,uv,None,cv2.INTER_LINEAR)
        row.update(rows=h, columns=w, step_mm=[1000*math.hypot(*u) for u in (dx,dy)],
                   source_corners_px=[uv[i,j].tolist() for i,j in ((0,0),(0,w-1),(h-1,0),(h-1,w-1))])
        return image,uv


def shift(before, after, uv, *, half=7, search=12):
    """Compare a textured patch in two like views. Supply uint8 H×W×3 RGB arrays (image_array), integer [column,row] in before. Square half-width and ±search in pixels. Return best integer shift_px, RMS channel error there, at zero and at best alternative ≥3 px away on either axis; back_px is reverse-match offset from uv in the original window. Check limits, ambiguity, occlusion, nearby fixed patches and another view. Translation only; no depth, contact or stillness verdict."""
    import operator
    with _outcome('shift') as row:
        x,y = map(operator.index,uv)
        h,r = operator.index(half),operator.index(search)
        result = _shift(before,after,x,y,h,r)
        row.update(result,uv=[x,y],half=h,search=r)
        return result


def _shift(before,after,x,y,h,r):
    if before.shape != after.shape or before.shape[2:] != (3,) or any(str(a.dtype)!='uint8' for a in (before,after)):
        raise ValueError('use same-sized uint8 RGB arrays from lib.images.image_array, not image messages')
    if not 2<=h<=31 or not 3<=r<=40:
        raise ValueError(f'half={h}, search={r}; use 2..31 and 3..40 respectively for local shifts')
    height,width,_ = before.shape
    if min(x,y,width-1-x,height-1-y) < h+r:
        raise ValueError(f'patch at {x},{y} within {h+r} px of border: reduce search or choose an interior mark')

    def patch(img,i,j):
        return img[y+j-h:y+j+h+1,x+i-h:x+i+h+1].tobytes()

    def costs(ref,img):
        # dist on bytes promotes before subtraction; no unsigned wraparound.
        scale = math.sqrt(len(ref))
        return {(i,j):math.dist(ref,patch(img,i,j))/scale for i in range(-r,r+1) for j in range(-r,r+1)}

    forward = costs(patch(before,0,0),after)
    dx,dy = best = min(forward,key=forward.get)
    other = min((p for p in forward if max(abs(p[0]-dx),abs(p[1]-dy))>=3),key=forward.get)
    back = costs(patch(after,dx,dy),before)
    return dict(shift_px=list(best), at_limit=max(abs(dx),abs(dy))==r,
                rms=forward[best], zero_rms=forward[0,0], alt_px=list(other),
                alt_rms=forward[other], back_px=list(min(back,key=back.get)))


def shifts(before, after, uv0, uv1, *, search=16):
    """Compare independently picked displacements to two raw RGB patch matches. Same-sized uint8 RGB arrays, same view. uv0,uv1: matching lists of [column,row] pixels, e.g. two ends, support and fixed reference, picked in each image. Returns per mark pick_px (change), in_window, and matches at half widths 7 and 10: shift_px, error vs pick, reverse offset, boundary flag, alternate/best RMS ratio. dual_peak means both interior, exact reverse and ratios ≥2; NOT agreement, motion, stillness or identity. No depth or contact inference."""
    import operator
    with _outcome('shifts') as row:
        r = operator.index(search)
        a,b = list(uv0),list(uv1)
        if not a or len(a)!=len(b):
            raise ValueError(f'{len(a)} vs {len(b)} picks; supply matching nonempty lists, omit hidden marks from both')
        result = []
        for start,end in zip(a,b):
            x,y = map(float,start)
            u,v = map(float,end)
            if not all(map(math.isfinite,(x,y,u,v))):
                raise ValueError('use finite original pixels; omit missing marks rather than propagating them')
            if not (0<=u<after.shape[1] and 0<=v<after.shape[0]):
                raise ValueError(f'after pick {u},{v} outside image; undo crop and scale, verify visibility')
            change = [u-x,v-y]
            matches = []
            for h in (7,10):
                hit = _shift(before,after,round(x),round(y),h,r)
                matches.append(dict(half=h, shift_px=hit['shift_px'], back_px=hit['back_px'],
                                    at_limit=hit['at_limit'], miss_px=math.dist(hit['shift_px'],change),
                                    ratio=hit['alt_rms']/max(.001,hit['rms'])))
            result.append(dict(uv=[x,y], pick_px=change, in_window=max(map(abs,change))<=r,
                               matches=matches, dual_peak=all(not m['at_limit'] and m['back_px']==[0,0]
                                                              and m['ratio']>=2 for m in matches)))
        row.update(search=r,marks=result)
        return result


def stroke(v, start, end, uv=None):
    """Project a possible linear stroke. start,end are XYZ in the current view's reference frame (m); use view(relative_to=measured_housing) to remove housing motion. Returns endpoints and shift in pixels. Optional observed pixel uv of the SAME moving mark estimates signed travel from start along start→end by closest ray/line approach; also returns ray gap and reprojection error. Inspect visibility, shift vs pick noise and a second view. Not valid for rotation or unknown lateral motion."""
    import numpy as np
    with _outcome('stroke') as row:
        a,b = (np.asarray(x,float).reshape(3) for x in (start,end))
        length = math.dist(a,b)
        if not 1e-9 < length < math.inf:
            raise ValueError(f'stroke {length} m: supply two distinct finite XYZ points')
        inv = v.pose.inv()
        if min(inv.apply(a)[2], inv.apply(b)[2]) <= 0:
            raise ValueError('stroke behind camera: check view frame, depth and housing registration')
        p,q = v.pixels([a,b])
        out = dict(start_px=p.tolist(), end_px=q.tolist(), shift_px=math.dist(p,q))
        if uv is not None:
            axis = (b-a)/length
            ray = v.ray(uv)
            ray = ray/math.hypot(*ray)
            c = float(ray @ axis)
            det = 1-c*c
            if not det > 1e-8:
                raise ValueError(f'ray near stroke axis (sin²={det}); use a side view')
            w = v.pose.translation-a
            travel = float((w @ axis)-c*(w @ ray))/det
            depth = c*travel-float(w @ ray)
            mark = a+axis*travel
            if min(depth, inv.apply(mark)[2]) <= 0:
                raise ValueError(f'fitted range {depth} m: rematch the visible mark or change view')
            out.update(along_m=travel, gap_mm=1000*math.dist(mark,v.pose.translation+ray*depth),
                       error_px=math.dist(v.pixels([mark])[0],uv))
        row.update(out)
        return out


def edge_frame(plus, minus, back):
    """Make a pose seed from three noncollinear xyz points (m). Origin at edge midpoint, +X along minus→plus, +Y from back toward the edge, +Z by right hand. Check normal sign before fitting."""
    import numpy as np
    from scipy.spatial.transform import RigidTransform, Rotation
    with _outcome('edge_frame') as row:
        a,b = np.asarray(plus,float), np.asarray(minus,float)
        mid = (a+b)/2
        x = a-b
        z = np.cross(x,mid-back)
        if math.hypot(*z) < 1e-10:
            raise ValueError(f'edge cross product {math.hypot(*z)} m²; rematch noncollinear points')
        x,z = x/math.hypot(*x), z/math.hypot(*z)
        rot = Rotation.from_matrix(np.column_stack((x, np.cross(z,x), z)))
        row['seed'] = RigidTransform.from_components(mid,rot)
        return row['seed']


def fit(seed, observations):
    """Refine object pose (m) from known 3-D landmarks. observations=[(view, local_Nx3, uv_Nx2, scalar_weight), ...]. Same reference frame, correspondences and object pose across views. Return (RigidTransform, flat unweighted XY errors per view). Log worst_pick and any outside picks as zero-based [view,point] indices. Outside picks are INCLUDED but aren't measurements. Remove missing pairs from BOTH arrays for that view. Check residuals AND physical plausibility. No commands."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import RigidTransform, Rotation
    with _outcome('fit') as row:
        start = pose(seed)
        observations = list(observations)
        if sum(len(uv) for _,_,uv,_ in observations) < 3:
            raise ValueError('need at least three noncollinear landmarks and a nearby seed; add views')

        _review_pixels(row, [(v,uv) for v,_,uv,_ in observations])

        def residual(p):
            return [[float(ex) for pred, pixel in zip(v.pixels(p.apply(points)), uv, strict=True)
                     for ex in (pred - pixel)] for v,points,uv,_ in observations]

        def transform(x):
            return RigidTransform.from_components(x[:3], Rotation.from_rotvec(x[3:]))

        def loss(x):
            return [weight*e for errs,(_,_,_,weight) in zip(residual(transform(x)),observations) for e in errs]

        sol = least_squares(loss, [*start.translation,*start.rotation.as_rotvec()], max_nfev=100)
        p = transform(sol.x)
        errors = residual(p)
        worst,i,j = max((abs(e),i,j//2) for i,es in enumerate(errors) for j,e in enumerate(es))
        row.update(pose=p, converged=bool(sol.success), max_px=worst, worst_pick=[i,j])
        return p, errors


def circular(seed, views, *, normal=None):
    """Fit [x,y,z,radius] in m to visible arcs, without point matches. views=[(view,Nx2 pixels), ...] with distinct viewpoints of one stationary shape. Default: sphere silhouette (tangent rays). For a circular rim supply its plane normal in the common frame, e.g. normal=[0,0,1]. Use only the same physical boundary, sample broadly and give a nearby metric seed. Returns (xyzr, per_view_rms_mm). Cross-check another baseline; small residual is not size certainty."""
    import numpy as np
    from scipy.optimize import least_squares
    with _outcome('circular') as row:
        guess = np.asarray(seed, float).reshape(4)
        if not (math.isfinite(math.hypot(*guess)) and guess[3] > 0):
            raise ValueError(f'seed {guess}: supply finite XYZ and positive radius in metres')
        n = None
        if normal is not None:
            n = np.asarray(normal, float).reshape(3)
            length = math.hypot(*n)
            if not 1e-9 < length < math.inf:
                raise ValueError(f'normal length {length}; refit the rim plane')
            n = n / length
        data = []
        for v, pixels in views:
            rays = []
            for uv in pixels:
                d = v.ray(uv)
                d = d / math.hypot(*d)
                if n is not None and abs(float(d @ n)) < 1e-5:
                    raise ValueError(f'ray at {uv} grazes the rim plane; choose a less oblique view')
                rays.append(d)
            if len(rays) < 3:
                raise ValueError(f'got {len(rays)} boundary pixels; sample at least three per view')
            data.append((v.pose.translation, rays))
        if not any(math.dist(data[0][0], o) > 1e-6 for o, _ in data[1:]):
            raise ValueError(f'got {len(data)} views; use two different camera positions for scale')

        def residuals(x, check=False):
            groups = []
            for o, rays in data:
                delta = x[:3] - o
                group = []
                for d in rays:
                    t = float(d @ delta) if n is None else float(n @ delta)/float(n @ d)
                    if check and not t > 0:
                        raise ValueError(f'nonpositive range {t} m; check camera frames, normal and seed')
                    group.append(math.hypot(*(delta - d*t)) - x[3])
                groups.append(group)
            return groups

        residuals(guess, True)
        fit = least_squares(lambda x: [e for g in residuals(x) for e in g], guess,
                            loss='soft_l1', f_scale=.001, max_nfev=100)
        if not (fit.success and fit.x[3] > 0):
            raise ValueError(f'fit converged={fit.success}, radius={fit.x[3]} m; rematch arcs or improve baseline')
        rms = [1000*math.hypot(*g)/math.sqrt(len(g)) for g in residuals(fit.x, True)]
        row.update(xyzr_m=fit.x.tolist(), rms_mm=rms, rim=n is not None)
        return fit.x, rms


def _fit_ring(row, seed, views, axes=None):
    import numpy as np
    from scipy.optimize import least_squares
    from scipy.spatial.transform import RigidTransform, Rotation
    guess = list(map(float,seed))
    if len(guess)!=4 or not all(map(math.isfinite,guess)) or guess[3]<=0:
        raise ValueError('seed: finite center XYZ and positive radius in m')
    ref = Rotation.identity() if axes is None else axes
    if np.asarray(ref.as_quat()).shape!=(4,):
        raise ValueError('use one rotation for the reference axes')
    # Rotate directions and origins once into the seed basis. Use a normal
    # proportional to (a,b,1), so the fitted sign follows the supplied axis.
    inv = ref.inv()
    data = []
    observations = [(v,list(picks)) for v,picks in views]
    for v,picks in observations:
        if len(picks)<4:
            raise ValueError('pick at least four well-spaced points per view on the same edge')
        if not v.pose.single or not all(map(math.isfinite,v.pose.translation)):
            raise ValueError('each view needs one finite camera position')
        data.append((inv.apply(v.pose.translation),[inv.apply(v.ray(uv)) for uv in picks]))
    if not any(math.dist(data[0][0],o)>1e-6 for o,_ in data[1:]):
        raise ValueError('need two different camera positions for a ring fit')
    _review_pixels(row,observations)

    def residuals(x):
        a,b = x[4:]
        errors = []
        for origin,rays in data:
            delta = x[:3]-origin
            height = float(a*delta[0]+b*delta[1]+delta[2])
            group = []
            for ray in rays:
                den = float(a*ray[0]+b*ray[1]+ray[2])
                if abs(den)<1e-6 or not 0<(depth:=height/den)<math.inf:
                    raise ValueError('ray grazing or behind ring estimate; check views, plane and seed')
                group.append(math.hypot(*(delta-ray*depth))-x[3])
            errors.append(group)
        return errors

    x0 = [*inv.apply(guess[:3]),guess[3],0.,0.]
    sol = least_squares(lambda x: [e for group in residuals(x) for e in group],x0,max_nfev=100)
    radius = float(sol.x[3])
    if not sol.success or not 0<radius<math.inf:
        raise ValueError(f'ring fit converged={sol.success}, radius {radius}; recheck visible arcs and seed')
    a,b = map(float,sol.x[4:])
    tilt = Rotation.from_quat([-b,a,0,1+math.hypot(a,b,1)])
    frame = RigidTransform.from_components(ref.apply(sol.x[:3]),ref*tilt)
    errors = [[1000*float(e) for e in g] for g in residuals(sol.x)]
    row.update(rim=frame,radius_m=radius,tilt_deg=math.degrees(math.atan(math.hypot(a,b))),errors_mm=errors)
    return frame,radius,errors


def ring_pose(seed, views, *, axes=None):
    """Fit center, radius AND tilt to a planar circular boundary. seed=[x,y,z,radius] in m; views=[(sight_view,Nx2 original pixels), ...] in one frame. At least 4 spread picks/view, two distinct viewpoints of the same stationary edge. axes=one SciPy Rotation with +Z near expected normal, default identity. Returns (center pose, radius_m, signed radial errors per view in mm). Pose Z points along fitted normal; X/Y use least tilt from axes, NOT observed spin. Compare circular with fixed normal, omit suspect arcs, inspect logs for outside picks and tilt_deg FROM AXES. Narrow arcs, wrong boundaries and bad seeds can mimic tilt. No motion."""
    with _outcome('ring_pose') as row:
        return _fit_ring(row,seed,views,axes)


def outline(seed, sample, views, *, bounds=(-math.inf, math.inf), partial=False):
    """Fit a projected convex silhouette. sample(params) returns Nx3 model points in world metres; seed is a nearby parameter vector. views=[(view, contour_Nx2_px), ...] of the same stationary shape. Default requires COMPLETE contours. For partial=True select ONLY visible true outer boundary points in multiple views (never a crop or occluder edge); each point fits the projected envelope. Check multiple extremes; unseen dimensions can drift even with small residuals. Optional bounds=(lower_vector,upper_vector). Return (params, rms_px_per_view); verify depth separately."""
    import numpy as np
    from scipy.optimize import least_squares
    with _outcome('outline') as row:
        views = list(views)
        if not views or any(len(uv)<3 for _,uv in views):
            raise ValueError(f'got {len(views)} views; provide >=3 boundary points in each; default requires full contours')
        if partial and not any(math.dist(views[0][0].pose.translation,v.pose.translation)>1e-6 for v,_ in views[1:]):
            raise ValueError(f'{len(views)} views: for partial boundaries use different camera positions and a known shape')
        count = 128 if partial else 64
        angles = [i*2*math.pi/count for i in range(count)]
        axes = np.array([[math.cos(x) for x in angles],[math.sin(x) for x in angles]])

        measured = []
        for v,uv in views:
            proj = np.asarray(uv,float).reshape(-1,2) @ axes
            measured.append((v,proj if partial else proj.max(axis=0)))

        def residual(x):
            points = sample(x)
            errors = []
            for v,obs in measured:
                support = (v.pixels(points) @ axes).max(axis=0)
                # Partial: largest signed excess per point, not an invented back edge.
                errors.extend((obs-support).max(axis=1) if partial else support-obs)
            return errors

        sol = least_squares(residual, seed, bounds=bounds, loss='soft_l1', max_nfev=75)
        rms, start = [], 0
        for _,obs in measured:
            end = start+len(obs)
            rms.append(math.hypot(*sol.fun[start:end])/math.sqrt(len(obs)))
            start = end
        row.update(params=sol.x.tolist(), rms_px=rms, converged=bool(sol.success), partial=partial)
        return sol.x, rms
