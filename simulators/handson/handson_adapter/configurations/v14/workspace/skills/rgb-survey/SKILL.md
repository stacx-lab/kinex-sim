---
name: rgb-survey
description: Measure positions, working surfaces and motion from head and wrist RGB. Save optical poses, check image coverage, triangulate, register tools, test pickup, depth, drift and visibility.
---
**Can the image distinguish the motions that change your next action?** Save the unchanged scene, a fixed head view for motion, and a crossing view for depth. Keep marks on the moving part, its support and a fixed neighbor. Check whether small changes to your picks change the decision. Don't count a fit and its own projection as two observations.

### Get synchronized geometry

```python
from kinex import lib
from kinex.lib import bimanual as b, sight as v
# inside async main; no intervening wait
st, imgs = await b.observe()
rgb = lib.images.image_array(imgs[0])   # RGB message, not path
h,l = await v.view('head'), await v.view('left')
print(st['clock'],rgb.shape,h.width,l.width)
o,d = h.pose.translation, h.ray(u)      # u=[column,row]; ray returns ONE vector
x,gap = v.triangulate(h,u,l,w)          # w=same physical point on left; m, m
print(l.pixels([x]))                    # Nx3 → Nx2
```

1. Store camera name, clock, raw image **and the optical pose at exposure** before another wait. `old=v.saved('left',old_pose)` restores that view's geometry from the camera pose, e.g. `[x,y,z,qx,qy,qz,qw]` in metres. Not a palm, not a new measurement. Don't overwrite a live view or build one by unpacking attributes. Across times express both poses in a frame where the point stayed put. For carried marks use each instant's `palm.inv()*camera_pose` only if the grip held. Check an unused mark for slip.
2. Single message: `img=await device('head_camera').topic('image').next()` with `device` from `kinex`. Or unpack `img,depth=await lib.images.camera_frame('head_camera')`. `image_array` takes `img`, not the tuple. `finish(file=...)` takes messages or paths, not arrays or PIL objects. For derived PNGs use `cv2.imwrite('/tmp/detail.png',rgb[:,:,::-1])`. Keep originals. Cast to float before subtracting images.
3. Check each `height,width=rgb.shape[:2]`. Head 854×480, wrists 848×480 here. Don't stack unequal images directly. One point per call to `ray`, `line`, `plane` and `triangulate`. For multiple pairs use `[v.triangulate(h,a,l,c) for a,c in zip(hp,lp,strict=True)]`. For rotating a point by several angles use `[R.from_euler('x',a,degrees=True).apply(point) for a in angles]` with SciPy Rotation R. Try calculations on saved positions **before** combining with a wait.
4. Reads in one program need not be at one exposure. If a raw crop repeats exactly when the fixed background should move, or the scene changes at the same clock, check file order, camera, stage and frame age. Re-read without advancing time. Compare a fixed patch and a second view. Different pixels alone don't guarantee freshness. Treat contradictory epochs as missing. **Lost feedback:** stop affected devices first (`playbook`), recover the clock and hands, don't repeat a completed wait or action to replace a missing image.

### Reject false measurements before fitting

- Work in original pixels. Undo crop, montage offset and scale. Check `0<=u[0]<h.width and 0<=u[1]<h.height` for **each view**, then inspect the raw region. If glare, clipping or another object hides a landmark, omit that **model–pixel pair** in that view. Another camera may see it. A projected point halfway outside a crop may be visible in the original; outside the full image it's an extrapolation. Eleven low-error fits of one carried tool used such points. `line`, `plane`, `triangulate`, `fit` and `recheck` flag `outside` inputs by zero-based `[view,point]` in the log. They **still compute** with those inputs. Remove them before treating results as observed. Don't force equal counts across views or invent correspondences to complete a triangle.
- Check positive depth `(h.pose.inv().apply(X))[:,2]` for an array X of world points. `pixels` projects even points the camera couldn't see. Use `o,d=v.line(h,u)` for origin and **unit** direction, or normalize `h.ray(u)`. Match material corners, not changing extrema. A 1.3 mm stereo gap once matched a point behind an opaque rim to the outside. Check depth ordering, crossing angle, gap (`max_gap=` in m optional), dimensions and an unused visible feature. Rematch, change baseline or change model before trusting a surprising result.
- Manual geometry: camera pose = head mount or measured world palm × wrist mount (`device(name).profile['frames']['base']`, translation_m, rotation_xyzw). Use each color projection; undistort with k1,k2,p1,p2,k3, absent terms zero. Rotate `[x,y,1]` to the common frame. Solve `[d1,-d2] @ [s,t] ≈ o2-o1`, take midpoint at positive ranges. For OpenCV projection transform points to optical frame first, **then** pack contiguous float. A moving wrist creates a second viewpoint only for a stationary feature in the chosen frame.
- For known z use `x=v.plane(h,u,z)` or `o+d*(z-o[2])/d[2]`. Vary uncertain height: 10 mm can move XY several mm. Table, rim, bearing and top differ. A fit locked to guessed z **cannot measure rise or descent**. If the tip is hidden, compare exposed length against the current mouth.

### Does the baseline resolve the required depth?

Don't rank stereo pairs just by gap. With a ~6° crossing, even a ~1 mm gap has accompanied a ~42 mm change under one-pixel picking variations. An extrapolated wrist row 495 on a 480-high image gave a sub-mm gap. **Keep coverage checks in your wrapper** even if it hides logs. Use raw pixels; left and right lenses can differ even at equal resolution.

```python
# Separate measurement call. A,B world views, p,q the same material point.
s = v.baseline(A,p,B,q,error_px=1.)  # unchanged landmark
print(s['xyz'], s['gap_m'], s['angle_deg'], s['max_change_mm'])
```

- Or triangulate the original pick and the four (±1,±1) corners in each view in all 25 combinations. Compare XYZ changes to your available margin. `min_mm,max_mm` are signed component shifts, not bounds. The optional helper rejects clipped, parallel or behind-camera samples. If unstable, use a better separated existing pair, a wider feature or another constraint. Don't move a loaded grip for parallax.
- If the point moved rigidly **with** a carrier from measured world pose P to Q, instead use `v.baseline(A,p,B,q,carry=(P,Q))`. This maps the older optical pose to `Q*P.inv()*A.pose` and gives the point **at the later time**. Or rebuild the transformed view with `v.saved` and triangulate. A wrist fixed to that same carrier at both instants adds no baseline. Compare current simultaneous stereo or another mark: even two small-gap fits have differed by ~20 mm. No rigid assumption through slip or a regrasp.

### Does it follow the hand, the support or neither?

Choose two ends and a roll detail. Preserve the last verified registration and pick the marks anew **before** overlaying. For an array X of old world positions and measured palms P then Q:

```python
pred = (Q*P.inv()).apply(X)
c = v.recheck(h,picks,pred,alternative=X)  # current world head, fresh Nx2 picks
# equivalent: compare picks-h.pixels(pred) and picks-h.pixels(X)
```

- Read `error_px` (observed minus prediction), `miss_px`, `alt_miss_px` and `separation_px` **per point**. If support moved use `(F1*F0.inv()).apply(X)` instead of X with measured support frames F. If predictions are close compared to pick error, get a crossing view. On an empty lift one rigid prediction missed by ~1 px in head but ~29 in wrist. Both poor? Check yaw, slip, tilt, timing and changing silhouette. Check the hand's actual motion against its target separately.
- In the **same carrying wrist** at two times, rigid palm carry predicts each old pixel itself. Project the planted alternative using the **new** wrist pose. `v.ride(W0,W1,picks0,picks1,heights,support=(F0,F1))` does this with measured world views and old heights in m, one per mark. Omit support if fixed. Repeat across plausible heights. Test the tool and what it drives separately at first rise, turn and load (`precision-contact`). A still near mark can hide a pivot.
- For translation vs turn, using observed poses A then B, compare `B.apply(m)` with `B.apply(c)+A.rotation.apply(m-c)` for local center c and unused mark m (arrays). Project into the same current view. Check the residual before loading too: persistent model bias differs from new motion. For silhouettes recompute the apparent boundary from each viewpoint and compare **across** it. Circular arcs alone can't resolve roll.

### Measure a rigid pose

Choose a well-spaced triangle from physical landmarks. Use a consistent sign. `seed=v.edge_frame(plus,minus,back)` from triangulated XYZ gives origin at edge midpoint, +X minus→plus, +Y away from back, +Z by right hand. Check normal and scale. For known local coordinates in metres and original pixels:

```python
A,errs = v.fit(seed,[(h,model_h,hp,1.),(l,model_l,lp,.5)])
# model_l and lp may be a visible subset, in identical order
```

`fit` minimizes weighted pixel error over translation and rotation vector; returns pose and flat unweighted XY residuals per view. `worst_pick` and `outside` (if present) are zero-based [view,point] indices. **Outside picks remain in the solve** for explicit modeling; refit visible pairs for a measurement. `max_px` is worst coordinate, not point distance. Inspect individual views, geometry and visibility. Three points can be ambiguous. Exclude anything about to move from a rigid housing model. For a held object set `P=st['right']['palm']`, take **all** views with `relative_to=P` and fit in that measured frame. Update the operational transform after turns, grip change or release. Keep old and new predictions to compare on the next raw sample: newer can win in head and lose in wrist. If the offset keeps changing, reassess engagement instead of chasing it.

**No matching ends?** Mark two widely separated points on the same straight physical line in each view, ordered toward the same end. Visible sections needn't overlap. `a=v.edge_axis(h,[p0,p1],l,[q0,q1])` returns `unit` in the common frame. Or cross each pair of rays to get plane normals, cross the normals, normalize and project to verify sign. `points_m` are locations on the line, **not** its endpoints. Anchor with a matched mark. No axial travel or roll from a line alone. Don't mix cylinder sides. Check `cross_deg` and `jitter_deg` (largest unsigned change for one coordinate ±1 px; not a bound). Changing baseline cut sensitivity from ~7° to ~2° once. Even a wide crossing with only 12 px span gave ~4°. Seek longer edges, oblique views or matched ends. Check extrapolation against a spare mark.

### Fit the limiting surface

| Observable | Method and failure check |
|---|---|
| Rim or sphere | Pick widely spaced exposed pixels on one physical edge in multiple views. `xyzr,rms_mm=v.circular([x0,y0,z0,r0],[(h,hu),(l,lu)],normal=[0,0,1])` seeds metres, pixels Nx2, uses actual plane normal for rim, omit normal for sphere. Fit ray–plane radial distances or sphere-center to unit-ray line distances minus radius. Short nearly straight arcs can give ~.5 mm RMS and radius 18 instead of 21. |
| Convex silhouette, complete | Isolate one component per view. `params,rms_px=v.outline(seed,sample,[(h,hu),(l,lu)])` compares extrema along 64 directions. Supply `sample(params)` returning Nx3 model points in m, e.g. corners or two coaxial circles. Optional `bounds=(lo,hi)` must include seed. No clipping or intervening fingers. Check plausible depth and each view separately. |
| Only parts of convex boundary | Use `partial=True` in `outline`, sample the complete model but pick only exposed true outer boundary. Each pick is compared to the envelope via largest signed excess over 128 directional maxima. Fix known size; fit center and tilt from ends and sides. One edge can fit twofold different widths. Side walls alone don't constrain axial travel. Omit internal seams, fingers and image borders. |

**Unknown tilt of a circular edge?** Compare the known-plane fit above with a free one before deciding height or level. Keep the same inner or outer edge and sample widely separated arcs, at least four points per view. A seed from the fixed-plane solution can help.

```python
import math
F,r,errors = v.ring_pose(xyzr,[(h,hu),(l,lu)])   # seed [x,y,z,r], m
n = F.rotation.apply([0,0,1])                     # fitted plane normal
low_z = F.translation[2] - r*math.hypot(n[0],n[1])  # ring only, not the underside
```

For a tilted or vertical face give `axes=R` (SciPy Rotation) with +Z near the expected normal. `tilt_deg` in the log is from that axis, not always world vertical. No observed spin. Equivalent: adjust center c, radius r and normal `n=R.apply([a,b,1])` to minimize `norm(o+d*((c-o)@n)/(d@n)-c)-r` across rays. Require positive ranges and avoid grazing. Compare predicted curves on **withheld** pixels and refit dropping whole arcs. Free tilt once reduced withheld error ~6.8→2.1 px and put the low edge ~17 mm lower; elsewhere a 1° fit moved that estimate over 20 mm on omission. A free fit can absorb a mixed edge. Don't level or enter a tight gap from an unstable estimate.

**For clearance**, fit the inner throat separately from outer bevel and every contender at its own depth. Perturb all picks coherently inward then outward 1–2 px and change baseline. A ~.4 mm advantage has reversed with one pixel. One outer radius changed 30.9→32.2 against a 31.6 object; inner edge stayed near 25.6. Don't average different boundaries. Refit after lift: even 6 mm of grip shift can exceed clearance.

**Hold out an end or an arc.** Compare e.g. `l.pixels(sample(params))[:,1].max()` with the observed bottom row. Inspect scan lines at original scale, first/last object pixels not interior color or shadow. One side agreed within 1 px while another missed by ~16. Vary pick and size. Re-picking fixed a ring but not a missing cylinder end; get an oblique view of that end.

### Map a plane, not the whole scene

```python
import cv2
face,uv = v.rectify(h,rgb,[x0,y0,z],[.001,0,0],[0,-.001,0],(300,400))
cv2.imwrite('/tmp/face.png',face[:,:,::-1])
```

Top left = origin in view reference frame, here X right and Y up, 1 mm/px. Pixel (i,j) corresponds to origin + i·column + j·row_step. `uv[j,i]` is the source pick. Or project the grid and resample. Use measured in-plane vectors for a slope. Check bounds (outside black), scale, occlusion and unused marks. A 25 mm plane error displaced a far corner ~27 mm. Enlarging doesn't add resolution. Render a crossing view on the identical grid, vary height and compare corresponding boundaries, not different silhouettes. Two ends of one item agreed at heights ~20 mm apart. Don't align whole maps to hide that difference.

### Horizontal draw or settling?

At release compare the last supported sample, first small withdrawal and next visible step. Pure vertical motion preserves `atan2(d[1],d[0])` of a ray d from a **fixed** camera in world axes. Use separated persistent corners on each layer and a fixed reference. `r=v.bearings(h,[a0,b0,f0],[a1,b1,f1],error_px=2)` gives `change_mrad`, `range_mrad`. Or subtract angles wrapped at ±π, vary old/new picks independently. Predict signs: expansion can give opposite signs, a side draw two equal signs. Changes beyond uncertainty with quiet reference argue against pure settling, not specifically for draw over yaw or tilt. Zero can hide radial motion. Avoid near-vertical rays and silhouette extrema. Resolve with simultaneous stereo or intersect at plausible old/new heights allowing different drops. One row shift with ~90 mm draw was followed by another with <5 draw but ~16 drop. Don't extend a retreat to find out.

### Small changes and hidden strokes

1. **Before operating**, project both possible positions of the same mark: `h.pixels([start,end])` or `v.stroke(h,start,end)['shift_px']`. Compare projected separation from an adjacent fixed mark before/after. Include the loaded pad, preceding link, collar and body in visibility. A close end-on view may give <1 px. A 4 px shift with 4 px registration error or a covered strip is inconclusive. Check a side view now.
2. At first load and release, use raw unannotated images. For `a,c` RGB arrays, `v.shift(a,c,uv)` takes an integer pick in a, 15×15 patch, ±12 search. Independently re-pick two textured ends, support and reference in c. Compare `shift_px` to pick change. Distrust `at_limit`, reverse `back_px` away from [0,0] or near-tied `alt_rms` ≥3 px away. Repeat at `half=10`. Or `v.shifts(a,c,picks0,picks1)` checks ±16, half widths 7 and 10. `dual_peak` means both interior, exact reverse, alternate at least twice best RMS with small floor. Often within ~2 px of re-picks on texture; most moving marks don't qualify. Inspect `miss_px` at both scales. Missing match ≠ stillness.
3. Compare another cutoff and a physical edge if a color centroid disagrees. Glints, shadows, newly exposed pixels, flat interiors and patches spanning bodies mislead. An overlaid grid matched at zero despite motion. A wider search recovered one corner but perfectly reversed a wrong graphic too. Trust changes across an edge more than along. With fixed camera and similar depths subtract support motion first. Compare two stationary references for noise.
4. For a known straight guide, `v.stroke(h,start,end,uv=current_pixel)` estimates `along_m` by closest ray approach. Inspect `gap_mm`, `error_px`, plausible depth and independent stereo if possible. Use `await v.view('head',relative_to=housing)` for coordinates in a freshly fitted housing. Subtract relative change predicted by that rigid fit excluding the moving part. Compare remainder along and across the projected stroke with unloaded variation. A large transverse residual, moving support, uncertain direction, shared picks, rotation or a hidden strip leaves travel unresolved. No extra activation to obtain a measurement (`actuate-controls`).
