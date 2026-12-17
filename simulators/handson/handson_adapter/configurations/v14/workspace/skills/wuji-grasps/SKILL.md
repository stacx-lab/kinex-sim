---
name: wuji-grasps
description: Fit a three-pad grip across flat sides, choose a pinch or wrap, check all links and arm reach, verify pickup and keep room for work and release.
---
**Which two surfaces can hold without occupying the work?** Plan backward from the first external load: a turn, push, transfer or release. Check the operator or second grip, the rigid material behind it and the full exit. Mark an uninterrupted section and a visible detail at each end. A successful lift can still leave a blocked face or a pad over a bend. Use `playbook` for stage checks, `rgb-survey` for geometry and `shared-loads` for grip offset versus working room. In exec `from kinex.lib import wuji as w, bimanual as b`.

### Fit the contact before choosing the route

1. Draw pads on the usable material in its own frame. Include pad thickness, entry gap, edge inset and slip allowance. For thin work compare holding across both axes. A short span can consume a whole working face; a longer span across ends can leave the middle clear. For a fixed piece fit to the required location. For a moving guide bracket different edges with separated pads, not a row pushing from behind. Leave spare fingers above and outside the entire work path.
2. Pick two wrist attitudes to reach the **same** required centers. Fit approach and engagement separately. Screen through work and exit, including the operator and reaction together (`actuate-controls`). A held object can shift relative to an unchanged hand. Preserve the original plan for comparison.
3. Check actual entry before closing. Bad plan → change wrist, section or shape. Good fit but poor delivery → inspect reach, obstruction and lag. Don't descend to cure tilt. Leave the load supported, clear, remap and re-enter open. If only one unused digit is close compare tucking it, checking its own path too.

```python
# goals: {digit 1..5: world XYZ center in m}; q0: feasible 20-rad seed
P,q,err = w.fit_contacts(side,P0,q0,goals)
L = w.fingers(side,q,P)
r = w.bands(L,F,{2:(lo,hi),4:(lo,hi)})   # F at support, Z along adjustment
```

- Digit numbers 1 thumb to 5 little. `L[digit-1]` holds link1…4 then tip, `[5,5,3]` overall; `L[:,4]` are **centers**, not surfaces. Omit P for palm coordinates. Equivalent index tip `P.apply(model.fk(q,side+'_finger2_tip').translation)`. `w.tip_pose(side,q,2,x,R)` puts index center at world x for SciPy Rotation R: palm translation `x-R.apply(local_tip)`.
- `fit_contacts` returns residual vectors in mm. Wrist fixed unless `freedom=(dx,dy,dz,rx,ry,rz)` bounds change in world metres/rad. Compare fixed and limited freedom. Inspect `reach_spare_mm` in log: summed link length minus root-to-goal distance. Negative excludes that tip center at this palm only; positive doesn't prove joint fit, clearance or engagement.
- **Can one shift seat all pads?** For permitted heights `[lo,hi]` per required digit in F, m, intersect `[lo−z,hi−z]` over actual tip heights z. `common_mm` lower > upper → translation alone cannot. Heights 8,18,31,48 mm for a 0–15 band allow at most 8 down at the low end but require 33 at the high end. Use separate bands on stepped or opposing faces. Check `tips_mm`, `joint4_mm` and overlap along the finite edge too. Repeat on measured entry.

### Fit opposing sides before closing

For a block, low plate, lip or handle section, put frame F at the **section center**, X from thumb to opposing side, Y along the usable sides. Use full width W and uninterrupted length L at pad height. Compare both axes if possible. For a tripod, center the thumb along Y and space index and middle on either side of its station. Check **end room**, not only width or height. Short sides may favor two pads; longer ones can take more.

```python
# gap and edge: chosen face clearance and end inset of pad centers, m
tips = w.fingers(side,q,P)[:,4]   # world m; use the actual shape too
r = w.straddle(F,(W,L),tips[:1],tips[1:3],clearance=gap,inset=edge)
```

For a pad on side s=±1, `face_mm` measures outward `s*x−W/2`, `end_mm` measures `L/2−abs(y)` in F, returned in mm. Check Z independently. `x_shift_mm`,`y_shift_mm` are common open-entry shifts meeting minimum face gap and end inset (inputs m); reversed interval → change shape, section or wrist. `bracket_mm` positive when the opposing Y range spans the thumb station. Shifting alone can't fix disjoint stations. Count only participating digits: including a loaded ring changed −5 to +16. A thumb ~4 from the end with both partners >28 to one side ended off the edge. Refit across the other axis left ≥12 end room and the load followed. Neither number certifies capture.

**Size the opening and the occupied grip separately.** Approximate center spans in mm (open → occupied): across 30 and 40, ~64→46 and 72→59; across 74, ~114→91–92; across 86, ~114→104. Index–middle separation along the side ~18–20. These aren't pad dimensions. In one broad hold, across entry and engagement the first three centers needed ~21 along Y; adding the ring needed ~42. On a 50-long side that leaves at best ~14.5 vs 4 at the ends. Try a **longer** opposing span with fewer participating digits, or an offset, if it opens access. Include the unused fingers as obstacles.

### Make a three-pad alternative at either axis

When a wrap would fill the working face, **fit the free closure too**. At stock `wide` the first three pad centers bracket by +7 mm open but **−6** at firm demand. With ring, +15. Simply lifting the ring out of that grip loses opposition. For flat parallel sides try:

```python
# F at section center at desired pad height, X thumb→fingers, Z toward palm.
# W and L full width across X and usable length along Y, in m.
g = w.tripod(side,F,(W,L),offset=0.,inset=.009)
P = g['palm']
op,light,close = g['open'],g['light'],g['close']   # dry shapes, not a sequence
pred = w.fingers(side,g['occupied'],P)             # clearance estimate ONLY
```

- Compare **both axes and their signs**. Positive `offset` shifts the whole plan along F's Y. Allow for slip, direction error and finite pads. At 118 open span and 20 partner separation, 3° yaw error cut bracket from 10 to ~4; 5° lost it. Check actual entry again. Negative `end_spare_mm` after inset is rejected; for a square too short even at center, try a two-pad grip, another section or a proven seed instead of shaving off the margin.
- Optional dry construction, also by hand: start `wide` open with unused ring/little each `[-.15,0,0,0]`; at section Ry132.5 anchor the open thumb, lock the palm. Fit T/I/M at the same height; thumb at midstation, partners ±10 mm either side (left index at −10; right reversed). Aim open centers 13 outside each face, predicted occupied ~9.5; compare free closures at 4 and 0 **outside**. `fit_contacts` separately from the open seed. These are illustrative spans, not pad radii, loads or force limits. Compare pitches. At 100 width a dry fit missed by <.1 yet a shaft passed within 3 of an upper edge. Check `w.sweep`, `w.box_gaps`, table, sides, joint 4, parked digits, other hand and exit. A close free pose can intersect the part by design; **never enter with it**.
- Verify entry open → progressive supported close → check heights, bracketing, span and actual load → separate short rise if allowed. Never command `occupied` as a squeeze. Stop closing when secure; don't blindly send both demands. Check both ends against support before carrying, then register work to the **measured** hand (`shared-loads`). Keep the established hold when it already permits the work.

### Choose purchase by what can slip

- **Wrap:** put F on centerline with Z along feature and Y into it from working side. Inspect `F.inv().apply(L[:,4])*1000` or `c=w.coverage(F,L[:,4])`. Check axial stations, radii vs surface and shafts. Exclude distant tips. Positive `margin_mm` puts the axis inside the projected XY polygon. Check actual depth: interpolate Y where each thumb-to-pad chord crosses X=0 (`crossings_mm` from point 0, zero-based pairs). Two holds straddled X, but one reached ~12 mm behind and another stopped ~21 in front. If shallow, compare a broader wrap at another height outside the lane, not just more vertical spread. Vary center. A remote tip can give false enclosure; an opposing pinch needn't surround the axis. Compare open, actual close and first load.
- **Bar:** thumb underneath near midspan, two or three upper pads separated along the bar and bracketing the thumb station. Check height gap against thickness plus pad allowance. Enter open underneath and above, seat then close. Compare radial pinch. Check end distances after loading; broad spread can still slide off the end. For torque use a real projection or reach behind the axis. Stillness on support doesn't show a brace.
- **Long implement:** project pads onto line from butt to head transition. Check **both** end distances. Reserve uninterrupted material for neighboring links, approach room at the head and a view through the first turn. A long unsupported working end can amplify small rolls. If a flat shaft slips in a turn and later stands supported, fit the actual lean, surround with open curls, snug then wrap before lifting.
- **Low sides:** keep three opposing pads at usable heights at once and unused digits clear. Where permitted this can support presentation, turning or exchange. Fit the open thumb T against spaced index I and middle M, then engagement at that wrist. If entry is difficult compare the original pitch with an alternative matching the XZ inclination of thumb→mean opposite chord. Point yaw X toward the fingers; pitch = palm-local seed inclination minus desired inclination in yaw axes. Anchor the thumb with `tip_pose` or:

```python
# Broad section example. F at desired pad height, +X thumb→partners, world Z up.
# W measured width in metres; size to your own section. Compare against stock.
P0,qs = w.seed(side,'wide',F.translation,yaw_deg)
h = 1 if side=='left' else -1
def stations(extra,dy):
    a = W/2 + extra
    return {1:F.apply([-a,0,0]),2:F.apply([a,-h*dy,0]),3:F.apply([a,h*dy,0])}
entry = stations(.014,.010)         # scale example only
occupied = stations(.0095,.009)    # anticipated deflected centers, NOT close command
P1,pitch_deg,miss = w.pinch_pose(side,qs[0],yaw_deg,entry)
_,open_q,err = w.fit_contacts(side,P1,qs[0],entry)
_,loaded_q,err2 = w.fit_contacts(side,P1,qs[0],occupied)
```

A level chord with open `wide` gives ~131° vs stock 123°, vertical spread ~5 instead of ~18 mm. Higher opposing stations can make it **worse**. In dry fits across ~95, re-anchoring the open thumb at +2° beyond the chord recovered ~3 mm of reach spare; another +2° put an idle ring below the intended plane. Check `reach_spare_mm`, all fitted heights, the whole descent and later working room. This fit is optional, not evidence a grip will hold.

**Before sending anything**, compare `open_q`, projected `loaded_q` and free FK of the seed's contact and firm targets at that palm. Select a closure that would **narrow** the occupied span without losing the bracket, crossing the support or introducing an unwanted digit. Refit if needed. Don't send the occupied fit as a squeeze. Descend open → verify entry → close progressively while supported → compare measured span, both heights and opposition → separate short test rise if allowed. Never change pitch under load to fix entry.

### Starting shapes

Thumb→little, four joints each in rad. Use `lib.kinematics.joint_model(side+'_hand').names`, not a home dict. `lo,hi=b.bounds(side+'_hand')` or model.joints `j['limits']['min']`/`['max']`; same for arms. Rounding −.1387 to −.139 can fail. Revise targets then check FK; don't clip measured feedback.

`P,qs=w.seed(side,kind,center,yaw_deg)` returns palm plan and progressive shapes. Center = grip section world XYZ **m**. Rz(yaw)Ry(pitch); translation = center + Rz(yaw)·offset. At pitch 90° yaw zero, palm X down, Y left, Z forward. Align yaw Y with length by `degrees(atan2(-dx,dy))`, oppose across yaw X. Check both signs. Mirroring flips lateral offset and nonthumb joint 2; verify thumb separately. Dimensions below mm; angles °.

| Kind | Starting geometry and use |
|---|---|
| `tab` | Flat ~28 wide, pitch 120. Five shapes. Open ~55 above, preshape ~6 high, near then snug or firm. Short tripod alternative offset (−92, ±11, 115.5) ± left/right. Thumb vs index/middle, tuck others. Index/middle joint 2 around ±.09/±.05, thumb joint 2 ~.08→.135→.225. Check departure too. |
| `rod`, `shaft` | ~35 cylinder pitch 96, slim handle pitch 115 respectively. Leave tip room under sides. Balance leverage against access. |
| `body`, `wide` | ~55 offset (−79,−4,120) pitch 126 or ~74 (−83,−5,122) pitch 123. Descend open outside, contact then firm. Rounded load: aim ~7–12 below equator if clear, check actual contacts below center not crown. Lower regrasp with stronger **pre-lift** curl recovered simultaneous slips. |
| `round`, `rim` | ~80 upright offset (−100,6,112) pitch 117: wrap midway away from projections. On a taper prefer a broad section with shoulder. ~120 diameter rim: radial enclosure, center at intended fingertip plane, proximal links outside; inspect whole circumference. |

**Side entry and large turns.** A clear top favors a descending wrap. With a projection or occupied top, also screen a side entry around the body. For a round, rectangular or tapered section, start with the seed at the **origin**, yaw zero. Plan a grip frame at the section center, X across the section and Y along its length. Transform **both** palm offset and rotation by that frame. Check all fingers above support; moving the wrist alone doesn't turn a grasp around the part.

- To lift the +Y end, yaw that frame to the observed axis, then roll about local X toward +90° in stages (−90° lifts −Y). Thus `frame = translation(center) * Rz(yaw) * Rx(roll)` and `palm = frame * seed_palm` in pose notation. At +90° the seed's +Z offset is now toward local −Y of the yaw frame. Check which side is actually clear. For righting, allow for the descending end; compare the heights of both ends and a mark on the side after each step.
- For a large change of facing, mark the actual front independently of the grip. Can the wrist **finish and exit** as well as enter? If not, and placing it down is allowed, choose an intermediate orientation reachable by both the ending grip and a fresh approach. Lower onto broad support, verify upright or stable, open, confirm separation, clear, refit and take the next grip. Recheck lift before the next turn. A half turn of a round body may require more than one purchase even though the starting and finishing outlines coincide.

**Adjacent pads** for a narrow brace or where thumb blocks entry. Pitch ~105–106°, h=+1 left, −1 right. For rotation R, `u=R.apply([0,h,0])` points index→middle. Try `[.25,.48,1.4,1.1, .48,.02*h,.48,.18, .56,.01*h,.42,.17]+[1.28,0,1.46,1.02]*2`. Check folded digits. For midpoint C use translation `C-R.apply(w.fingers(side,q)[1:3,4].mean(0))`. Fit `{2:C-d*u/2,3:C+d*u/2}` with e.g. d=.029 m and `freedom=(.008,.008,.008,.12,.12,.02)`. Lock fitted palm, refit open and closed. Compare 32–52 mm open vs 9–10 free closed. After a ~.16–.38 s closure measure actual distance from index to middle, repeat on lift. Loaded ~26–34 has stayed above free, empty fallen to ~9. Check stagger along object as well: even at ~34, yaw and neighbor motion have accompanied vector change. Verify visible attachment.

**Interior:** enter narrow then spread opposed digits (~.08–.13 rad each). Verify which boundaries rise. If everything follows, lower, release, anchor outer support if allowed. **Wide fork:** where a wrap won't enter or hook slips, palm Z forward, index and little either side, middle and ring curled back. Fit both at shallowest accessible section. Look down the approach axis: check thumb, lip and neither pad threaded an opening. Close spread without axial push. Test short straight withdrawal before raising; a projection can turn the body during a draw.

### Screen the entire sweep, especially the return

```python
a = st[side]  # measured state
links,near = w.sweep(side,(a['palm'],a['hand']),(P,q),spheres=[(center,radius)])
gaps = w.box_gaps(links,box_pose,[sx,sy,sz])  # full lengths, m
```

- `links` shape `(steps+1,5,5,3)`, Z `links[...,2]`. `near` lists minimum gap **mm**, digit, link and sample per sphere. `box_gaps` returns minimum **m** per digit, logs `closest_sample` from 0, `closest_link` from 1, `fraction_on_link` (1 on link 4 = tip). Or interpolate translation, shortest rotation and q, test whole segments at each sample via `fingers`. Repeat finer at close passes and with delayed shape changes, previous target and likely obstacle motion. Nominal interpolation isn't controller motion; include skin, palm, arm, payload and tracking error.
- Check every withdrawal, turn, descent from hover, close, reopening and exit. End gaps ~72/125 and midpoint ~33 once hid ~5 earlier during thumb change. A spare digit on combined return passed within mm of a control yet ended >40 away. Compare clearing in present shape → turn and separately tuck outside → fresh approach. Verify each before next. Even unchanged straight fingers can be close.
- Recompute nearest link after a miss. One plan put a ring shaft ~9 mm away with tip ~35 away. Measured endpoints instead put a thumb joint nearest (~8); neither path proves contact. Compare changing wrist at same tip station. Test a stationary obstacle first. If safe only with its immediate motion, change or shorten the path.
- **Crowded grip:** project the neighbor as stationary into the descent view. Mark both ends, broad shoulders, support and target. A shoulder lay ~6 mm from a planned distal link while neck ~24 away. Inspect after descent **before** closing, on partial close and first rise. If neighbor turns or rises, don't add lifting retreat. Plan outward or vertical escape for the whole load, not just handle. Change section or approach if no clear straddle. A closer handle isn't necessarily better isolated.

### Check elbow room both ways

A retreat can be **too near**. Shoulder S = arm base applied to `[0,0,.1745]`; wrist W = world palm applied to `[0,0,-.090]` (m). Track `1000*math.dist(S,W)` and `q4=st[side]['arm'][3]` on approach, work and exit.

- Straight q4≈+.06937 rad, ~610.36 mm. Below this q4 the minimum radius is ~518.48 mm; above, ~209.88 mm. Continuous bend change passes through straight. Inside overlap, distance alone doesn't tell which. Read actual joints each leg near straight.
- `await b.probe(side,[hover,down,lift,turn,place])` returns successive FK estimates seeded at measured joints. Inspect log `elbow`: target radius and inward/outward spare from measured bend, then preceding **fit**. `stage` flags negative spare from **returned** bend. Negative inward rules out this wrist on that bend. Don't force a switch or wait for an impossible posture. Positive doesn't check other limits or collisions. A fit on another bend may not arrive. A sub-mm probe miss can precede cm tracking error.
- Compare shorter pull with rotation D about shoulder: center `S+D.apply(P.translation-S)`, attitude `D*P.rotation`. Preserves radius at endpoint **not** in between. Screen elbow, load, both arms and previous target. A large Cartesian retreat can worsen a loaded miss. Stop on fault or unexpected contact. Use one checked leg. If loaded turn won't fit, restore support and change pickup rather than stacking corrections.
- **Empty approach stalled high:** preserve a good partner. If possible compare yaw changes ~35–55° around section, recompute offset. At 100 radius the palm shifts ~60–92. Screen hover ~60–120 above, descend open in steps. If high reach fails lower outside, approach obliquely. Check on return too. If tips steady at support but palm high inspect blocked links. At elbow limit in free space compare `model.fk(q)` along interpolated **arm joints** to feasible nearby posture. Transform from base to world and screen a short detour; not joint commands. If one side on top, stop, clear outward, lower wider and slide in.

### Acquire, lift, then test the first work

1. Out of reach? If permitted draw on support **before** rotation. Plan where whole body can still rest with opposing access. A hook translates without holding weight. Try just beyond a lip rather than dragging over the top. Draw in, unload and clear. Track both ends. Recatch a long shaft after drawing one end. Low end pushes can turn on support before pickup. Watch far sweep. Don't draw right to an edge before securing body or depend on a big loaded reversal.
2. Verify straddle. Close in place, e.g. `await b.stage(.4,hands={side:qs[1]})`. Inspect actual joints, thumb and object. Firm if needed. Thumb joint 2 and finger base residuals suggest loading; table or wrong neighbor can also load fingers. Not force.
3. Retain hand targets, separate short rise e.g. +30–60 mm in ~.4–.7 s over support if allowed. Palm stayed → check limits, obstructions and lateral room, not tighter grip. Tips rose alone → support, open clear, refit section and depth. Handle up but far end down → pivot. ~28 mm palm rise yielded ~4 at far end; one view matched rigid carry, crossing view missed ~29 px. Lower section and shorter offset recovered full lift. Load followed → save **loaded** q, two ends and off-axis detail. Extra tightening in air has dropped loads.
4. Try a small first turn over recoverable area. Recheck at the **first external resistance** even with perfect palm tracking. A shaft contour that shifted ~15 and another ~23 px preceded loss with <1 mm palm errors; another settled after a small change. Track actual material at both ends plus roll in a second view, not just silhouette. Keep post-lift and pre-work baselines through the next increment. On divergence preserve independent support, unload when allowed and refit grip, not just destination. After two flat misses change approach or support.
5. `w.opposition(side,held_q,now_q,closed_q)` compares thumb to other tips; `pairs=[(2,3)]` index→middle, `[(3,4)]` middle→ring. Or compare `t[j-1]-t[i-1]` for `t=w.fingers(side,q)[:,4]` at fixed baseline, preceding and current samples. `span_change_mm` signed, `transverse_mm` perpendicular to earlier vector. Compare multiple pairs, **unchanged closure**. `free` is FK of targets. ~1.45 mm change with <1 shrink preceded a ~24 px end jump. ~45–46 span hid ~39 vector change and ~180 far-end miss. Several spans can shrink together on taking weight and hold. Don't wait for a vector warning: >10 px shift can precede even 1 mm change. Distinguish stable new offset from continued drift. For an operating digit `w.advance(side,digit,(P0,q0),(P1,q1),axis)` separates palm and finger terms, not part travel. See `shared-loads` and `precision-contact`.
