---
name: shared-loads
description: Stabilize a part without blocking the other hand. Choose pin versus end grip, present a work face, carry, level, cross a lip, regrasp or hand off.
---
**Specify what stays fixed, relative to what and from when.** Keep a required site fixed. Match roles, contact restrictions and any required support from below. One shared body → use one measured frame. Two bodies → track two offsets. Handoff → verify overlap before unloading. A still hand doesn't prove a still object. Follow `playbook` and `wuji-grasps`; examples use `from kinex.lib import bimanual as b, wuji as w`.

### Compare working holds at the same final contact

**Before picking a convenient hold, can it actually deliver?** Draw the work patch and the other hand or tool **back from its working end**. Compare the easy hold against one that changes the limiting clearance. A pin may expose an edge but preclude a handoff, a slide may change access without buying height, a wrap may secure the body but block the operator. Make the alternative concrete on paper, not in contact:

| Need | Check now |
|---|---|
| Fixed receiver or fixture | Work at the required location. A surface pin can resist a downward load; compare accessible sides or ends for lateral control. Change the permitted operating posture, not the fixed location. |
| Exposed work surface | Draw the holding patch and the **different** working patch. Check pad inset at actual contact height, working inset after alignment error, distance from working end, every intervening link and exit. Improving one inset can consume the other. See `actuate-controls` for range and path. |
| Choice of support | If permitted compare a pin with opposed sides. Opposing across the ends of a shallow piece can leave the broad face free. If relocating anyway, prefer a presentation that buys useful working distance as well as reach. Verify the grip, test a short rise, **then** secure the intended working pose before the other hand's final approach. |
| Twist or side load | Reach beyond the axis, not a row of contacts on one side. For an external bar try thumb beneath and two or three pads spaced above. For a tall body wrap around the far side above or below the working lane. Include the tool head and shaft against every supporting digit. Test reaction on the first short allowed gain. |
| Room below later | Choose a lifting grip now rather than a top pin. Preserve it through detours. Recheck both ends after raising: one can rise 16 mm while the other rises 2. A broad underhand grip with opposed thumb has carried loose stacks without coordinating two marginal reaches. |
| A further operation | Reserve a free digit and a rigid reaction at the loaded pose, not just hover. For `L=w.fingers(side,q,P)[i]` (thumb i=0), compare distance from `L[0]` to desired tip center with summed link lengths. If longer, curl won't bridge the gap. If shorter, still check posture and shafts. |

### Fit the grip around the work

1. For an offset brace or end grip, put X across the section, Y along the sides. At the same operating pose draw two **finite** segments: the working path and the body behind the working point. Include adjacent digits or a second handle. A side approach may fit under an arch that a vertical entry cannot. Check both gaps **and** any unsupported travel (`actuate-controls`).
2. Pool active pad stations y at entry and expected engagement. For centered usable side length L and required end inset e, shift interval = `[−L/2+e−min(y), L/2−e−max(y)]`. Reversed? Change pad count, axis or grip. Inside it, compare the centered grip and one away from the operator. Example: on an 80 mm side with y from −19 to +10 and e=9, shifts −12 to +21 fit. A +20 shift costs most of the positive margin. Check the full links; span alone won't show if it buys access.

```python
from kinex.lib import pathcheck as pc
# Flat sides: F=world section at pickup pad height, X thumb→partners, Z toward palm.
# D=desired pose of THAT section at work. For a fixed site D=F. Lengths in m.
g = w.tripod(side,F,(W,L),inset=e)               # dry, see wuji-grasps
P = D * F.inv() * g['palm']                     # hypothetical, not after slip
links = w.fingers(side,g['occupied'],P)          # do NOT command occupied
# O=working end, T=destination, B=back of implement, all at work.
# r1,r2 include combined thicknesses and uncertainties; alternative=offset along Y.
room = pc.workroom(L, g['stations_m'], D.rotation.apply([0,1,0]), links,
                   {'work':(O,T,r1), 'back':(O,B,r2)},
                   inset=e, shifts=[0.,alternative])
```

3. With any grip use the same call with your pooled stations and actual hand links, or test `distance(segment, each link) − allowance` at both offsets. In `choices` inspect `end_mm` after inset, both `lower_mm` after sampling allowance, nearest zero-based chains and `length_mm`. Negative end excludes; a negative lower estimate calls for review. These are **grip translations in a plan**, not a command to slide a loaded hand. Include palm and forearm separately. Check section depth, opposition, entry, arm reach at pickup **and** work, turns and exit. Flipping grip direction can open the lane but put a wrist beyond reach.
4. **Worked comparison, mm.** On an 86×50 face, tip at (0,0,40) working to z8, body extending 85 toward −Y. Opposing across X left ~6 end spare after 9 inset and ~34 centerline room behind the tip. Opposing across Y improved end spare to ~24 but left <1 behind. Shifting the second grip 20 toward −X traded end spare down to ~4 for ~20 behind. Change the body direction to −X instead and the first grip has <1. Subtract actual allowances; check arm reach too. **Rebuild** a chosen offset at pickup, don't change it under load.
5. If free to present the part, check a short rise over support. Replace F and its palm with the **same-time measured** part and hand at that rise. For a new desired part pose D, the tentative palm is `D * F.inv() * P_measured`. Route through checked intermediate attitudes. Confirm settled presentation, not just palm arrival, before the partner commits. If fixed, change only the permitted operator station or grip.

### Watch the support on the first external load

At a verified hold save measured palms, actual hands, active closure targets, two material marks and an off-axis detail. Keep that baseline. Save another just before external contact. **At the first reaction, did the relative gap shrink or did the pair move together and an edge rotate?** Recheck then, while the operating pose is still adjustable. Don't spend the remaining stability margin advancing both bodies for little relative gain. Check through the turn, release and first short withdrawal too.

```python
# held is the state from a stage or FIRST return of observe
now = await b.stage(t,palms={'left':P},watch=held)
_,imgs = await b.observe(('head','right'),())  # no more wait
old,new = held['right'],now['right']
w.opposition('right',old['hand'],new['hand'],closure)  # retained free target
```

- `watch` reads included sides without adding targets. Compare `right_palm_change_mm`, `right_palm_change_deg`, `right_change_rad` in the log or subtract measured translations and joint lists and compare relative rotations. For only joint change use `watch={'right':held_q}`. Comparing to the free target alone confuses preload with change. Replacing the baseline each stage can hide cumulative drift; ≤.0022 rad per step has accompanied ~4 mm palm drift.
- Track **pad vs material, material vs required frame, working end vs material** separately. A brace can follow the worker, erasing apparent progress. A holder can slip with no command. A steady opposing span or fingertip height misses common motion. Check the base independently. A new target sent simultaneously with a release doesn't show that support continued.
- For spans use `tips=w.fingers(side,q)[:,4]` then `math.dist(tips[0],tips[j])` for j=1,2,3 (thumb to index/middle/ring, m). Compare each vector to actual post-lift and nominal free closure. One middle span shrank 70→29 mm toward free 23 with <3 mm palm change, then the object dropped. Another stayed ~71 vs free 59 through tipping. One loaded pair can mask two collapsing. Compare the working end and roll detail too.
- Old targets stay active. With a clocked baseline `watch_dt_s` is elapsed time; `right_palm_avg_mm_s` is displacement norm divided by that time, **not** a prediction. Inspect the last two distinct clocks, finger bases and nearest edge as well as tips. A base can travel several cm more during the other hand's leg. A climbing hand has moved farther downward the next wait. No proof of direction or cause. Don't wait into danger for a second observation.
- If weakening or rolling, preserve support, ease the working hand safely, refit both ends and retest retention. On unexpected contact, fault or lost feedback stop first. Small residuals can accompany real load; empty effort channels and joint errors don't establish force.

### Carry one body on opposite sides

1. Set frame O at grip height, X along body, Y across. Plan `O*offset[side]`, allowing unequal access. Include overhangs, forearms, underside and the path out if one side unloads first. High and wide → descend **beside** → slide in → close. If caught above, stop and move that side out first, descend wider. Check both sides before loading.
2. For desired mean of four nonthumb tips C, `a=w.fingers(side,q)[1:,4,:].mean(axis=0)`; palm translation `C-R.apply(a)` at rotation R. Check every individual link. Examples in object axes, rotations ° and joints rad:
   - **Overhang:** two above and two below each end. `Ry(−61) Rz(90·h) Ry(180)`, h=+1 left, −1 right. Nonthumb joints 1/3/4 ~.4–.8 / 1 / .15. Spread joint 2 index→little near h·(−.11,−.03,.10,.025); check index/middle above and ring/little below. Slide in; move toward h·(.04,.14,−.06,−.12). Reserve lower-pair exit.
   - **Flush:** don't sweep underneath. On broad sides palm +Z forward, +X inward. Match several tips at different heights on one side plane, start near `[1,0,-.12,0]` each; adjust joint 1 for equal normal depth. On thin sections compare pitch ~100°, two spaced equal-height pads, middle more curled. Keep clear of table and neighbors.
3. Oppose in small stages. Inspect actual gap, slope, deflections and material marks. Milliradians can matter; avoid squeezing through tracking error. With grip targets retained, test lift together. A small horizontal component away from a limit can help. Count airborne dwell from **full** clearance only.
4. `st=await b.stage(t,palms=pair,hands=shapes)` sends before one wait. With measured palms `pair`, measured object A and desired D, `b.retarget(pair,A,D)` gives `{s:D*A.inv()*p for s,p in pair.items()}`. Follow one transform in stages. Check grip marks, actual displacement on each side, both edges and tip plane. Don't let one side run ahead. Release on support when appropriate, inspect lowest digit and recheck after clearing (`precision-contact`).

### Tilt, lag or reach limit

- Fit level from actual rim or support marks, not assumed wrist relation. For a circular edge fit a plane and radius to broad arcs in two views (`sight.ring_pose`, see `rgb-survey`). Check extrema, not just center height. If a **level** correction is required and grip stable, compare a small rotation D about measured center c: position `c+D.apply(P.translation-c)`, orientation `D*P.rotation`. Axis toward level = `cross(n,[0,0,1])` for upward unit normal n, scale to desired radians before `Rotation.from_rotvec`. Skip at zero; verify actual tilt, center, grip and rider before continuing. A smaller tilt has cost ~39 mm of center shift. With loose cargo translate first at a demonstrated attitude, test turn separately over usable support. Inspect both grips and possible landing before combining. A combined level shift and turn rose >300 mm above target; a distant recovery lost the load. After a large miss locate the actual load and plan only the next short supported step.
- Limit readings have preceded >100 mm of travel, favorable static fits >60 mm misses. If one side gains only a few mm, refit the lane or change support rather than pulling the pair apart. Even level fingers can yaw and dislodge a rider.
- At a palm-height limit, preserve normal gap. Rotate desired tips around each group's mean opposite the tilt; raise together. Fit fingers first. For world Y normals `P1,q1,res=w.fit_contacts(side,P,q,goals,weights=(1,3,1),freedom=(.02,.02,0,.2,.2,0))` also permits bounded wrist pitch/roll at fixed height. Check residuals and sweep. Recheck **both** edges: the former low edge can rise as the other falls. If tilt repeatedly reverses, lower to support, spread clear, regrasp lower with more digit travel, rematch depth and adjust spread with pitch. Tips have risen ~30 mm despite stalled wrists.

### Draw a carrier with loose cargo across a boundary

1. Park idle fingers outside the gap; keep any necessary brace clear of the lane. Recheck access after detours. A hook can draw without supporting weight. Work low on the carrier; a high sweep can move a rider far without moving its base. Check two rider corners vs rim. Prefer capturing near an accessible edge to sweeping its length. If a handle will turn the body toward a drop, compare opposed body contacts **before** reaching the edge.
2. Measure inward center margin m to support edge. For a level disk radius r, exposed depth at offset y along the edge is `sqrt(r*r-y*y)-m`, smaller at outer pads. Check bottom profile and height error. This isn't a balance test. Stop drawing as soon as insertion fits. Unload and sample the first small exit; backing away has drawn a rim many cm more. If margin is nearly spent, change contact while supported.
3. Roll palm-up **outside**, flatten and insert several tips, thumb above. If tips reach only rim height or thumb closes freely, clear and reseat lower. Or enter diagonally with low opposing brace, close, draw clear of obstruction and level. Else use paired supports. Verify opposition then test a short rise over remaining support. Check both edges, rider and lowest digit before crossing.
4. Distinguish **moves on support → follows first turn → arrives usable**. A large initial shift has accompanied both secure capture and loss. If left behind, lower and refit. If following but turning, keep capture, revise route, re-level or seat safely. Check apparent opening and base before releasing. For a circular rim the low point is `center_z-r*sin(tilt_from_level)` before bottom thickness. Check trailing side as well. Refit rider and rear edge at first advance and just before release. For a prop see `precision-contact`.
5. Treat destination exit as new even after clean staging. On support, ease or open, inspect underneath, compare two rim marks and one rider detail on first small retreat. All lower tips have stayed at the same height during an intended unload. A large shift that stops may include leveling. Check rider corner bearings in a fixed view (`sight.bearings`), then stereo depth. If still drawing, restore support and free caught fingers locally before a long retreat. Once clear correct only measured shortfall, low on the carrier, not high on its rider. Recheck both layers.

### Two independent paths

- **Mate:** turn each grasp about its measured object. Refit faces, signed normals and marks from crossing views. Tuck unused digits. Approach to positive gap; trim height and yaw independently. Near summed half-widths inspect tilt, contact and support clearance rather than squeezing further. If required raise the touching pair together and maintain the hold.
- **Cross:** assign destinations first. Test each lift. If both slip, lower and recenter before firming. Separate X lanes **before** reversing Y order (~175–180 mm X separation worked for compact loads, not a rule). Check bottoms above rims and forearms clear at closest passage. Descend over remeasured openings. For synchronized releases or thresholds reach both verified prestates, then send paired paths with matched times. Verify both effects.
- **Sort or relay:** reserve remaining footprints and reachable delivery side. Do accessible safe placements first if they free a lane; budget the awkward pickup and final exit. Pre-turn or stage blocking pieces in mutual reach. If cross-reach stalls and support is allowed, set down, unload, clear and regrasp from delivery side. Remeasure displaced containers and account for every target after crossings. Don't spend the margin polishing an acceptable placement.

### Transfer, touch or change grip

- **Takeover:** leave a second section or perpendicular faces free. Present by staged turn with donor secure. Check signed end before capture. A receiver frame can exchange X,Y and reverse Z. Screen both sets of links. Approach along receiver axis (e.g. 75→15→1 mm standoff). Close receiver with donor holding. Verify both loaded, ease donor in place. Verify receiver stays loaded and body registered **before** opening donor. Watch for pivot during opening even after quiet easing. If slipping, secure at new measured shape while supported. Verify before withdrawing. Unwind while lifting clear; check ends again.
- **Touch or overlap:** keep donor loaded. Verify actual contact on exposed material and any required airborne clearance along the full length. Offer flat fingers under the base; lower gently until loaded and move together if allowed. Sequential table pickups alone aren't overlap. A touch needn't become takeover; flight precludes table support.
- **Continuous grip change:** establish support. Track each contacting digit against a material landmark. Ease only partway toward measured shape. A small slide toward a narrow support preserved elevation where drawing away pivoted the load down. With stronger thumb-vs-two at the other end, sliding away also worked. Check displacement relative to held ends: both hands initially moved ~5 mm together once, then further easing let the working pads move ~35 while the brace stayed within ~1. Look for slip and tilt early. Restore opposition rather than sliding farther unloaded. Observe support every wait and respect release order.
