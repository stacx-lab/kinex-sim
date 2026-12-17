---
name: actuate-controls
description: Aim, press, squeeze, adjust, dispense and time inputs while maintaining support. Plan loaded working distance and distinguish movement from the effect at the destination.
---
**Where should the effect first appear, and how far must it travel?** Mark the exit or working end, the actual destination, the moving control and a fixed housing reference. Save their initial state before touching anything, even with a viewing hand. A pressed-looking part can start recessed. Neither a full stroke nor an indicator change proves delivery. Check prescribed hands, immobility, order, count, dwell and release. Normal feedback isn't completion (`playbook`).

### Decide the working distance before positioning

**Could this look perfectly aligned and still miss?** Measure the last gap **along the working line** first. Sliding a target under a tool can erase all crosswise error and none of that gap. For a limited stroke, short jet or uncertain reach, build the close, exposed alternative *before* committing to a slide. Keep fixed work fixed. Compare two permitted layouts on paper, not in contact:

`hold and site | pad inset | exposed work inset | gap at stroke | room behind tip | reaction | exit and time`

For example, say either arrangement centers a straight tool with a 12 mm work inset. At 180 mm unsupported distance a ±5° axis error alone costs ~16 mm; at 45 it costs ~4. The closer pose still fails if the working end fits but the shaft would pass through the supporting hand. Compare a different side or offset of the grip. If work must stay fixed, adjust only the allowed source or contact. For an uninterrupted stream use **observed landing**, not this straight-line example.

1. Fixed, in place or immobile? Preserve that location. Change only the permitted grip, source posture, orientation or contact. If support from beneath is required, don't exchange it for a free hold. Location selectable? A pin works well against downward force. If transporting anyway, prefer a hold across the ends that can **also** present the face near the working end, when grip, path and stability permit. For flat sides `g=wuji.tripod(side,F,(W,L))`: F at pad height, X across selected ends, Z toward palm; W across, L along in m. Compare both axes with the operator present (`shared-loads`, `wuji-grasps`).
2. Draw a holding patch and a **different** usable work patch in material coordinates. Holding margin = smallest pad-center inset less pad extent and slip. Work margin = smallest effect inset less width and aiming uncertainty. Check the holding hand doesn't screen or intercept the work. For opposed sides check pad height and **both ends** in the part frame, thumb between opposing stations (`wuji.straddle`, or compare Y ranges along each side). Check both margins during convergence; the hold can run off the edge as alignment improves. Track the body against the required frame too. Steady finger height is not enough.
3. Even if centered, does the effect **reach**? Allow for spread at each intervening link too. Compare the first *usable* surface, not just an arbitrary far plane. Unknown output range is neither zero nor infinite. Prefer less unsupported travel, other things equal; don't disturb a demonstrated delivery to reduce a distance. A continuous stream has worked over ~200 mm. A short visible plume has ended far short of its projected intersection. No universal gap.
4. If safe and allowed, establish and verify the selected working hold **before** positioning for the final alignment. If transporting the actuator, keep it free through transport. For a large facing change on a tall body, compare a side grip and a supported intermediate regrasp (`wuji-grasps`) before trying to steer by sliding the base. Leave room to disengage under projections. Seat and verify both ends before relinquishing a transport grip; check stability during opening and after withdrawal. If it must stay held, keep opposition through the whole stroke with an independent operating digit. **Re-fit at the last free stance.** Don't drive the control against the holder to finish aligning or plan to chase the output under an already active source.

### Price the path, not just the endpoint

Find the actual exit, underside, recessed opening or active face before it is hidden. Opposing wrist views from below can expose an overhang; a bay center can be off by more than a receiving radius. Mark the exposed edges and housing axis. Fit signed direction from well-separated features: a 2 mm disagreement across 20 costs ~20 at 200. For a target at `x` with normal `n`, use `hit=o+d*((n@(x-o))/(n@d))` for a forward, non-grazing ray. Vertical and face-normal projections can differ by a whole margin on a slope.

```python
from kinex.lib import pathcheck as pc, wuji as w, bimanual as b
# o=exit, hit=predicted destination, F=window center pose (XY in opening)
# All lengths m; r=section radius, L=available travel or None
m = pc.crossing(o,d,F,[width,height],radius=r,length=L)
links = w.fingers(side,q,P)   # holding hand at work; measured if available
near = pc.lane(o,hit,links,radius=allowance,angle_deg=spread)
```

- Or transform ray to F, intersect Z=0 and compare to half-widths; a round parallel bundle projects to half-width `r*hypot(1,d_x/d_z)` in X, similarly Y. Its axial reach about the center spans ±`r*hypot(d_x,d_y)/abs(d_z)`. Check `station_mm − axial_half_span_mm` forward, both `inset_mm`, `full_spare_mm` at farthest part if range known. Repeat at both faces of thick openings, and over plausible directions. Negative inset excludes a **full** crossing there, not all overlap. Not a spread, arc or falling stream model.
- Check two segments: **out to the destination and back along the rigid tool**. Project from the real tip at working height, not from an infinite overhead approach. A tip-only check once gave ~33 mm to an axis where a finger shaft came within ~10. `pathcheck.workroom` compares multiple segments and grip offsets (`shared-loads`). Or sample each segment and measure distance to the nearest link at each station, minus combined radii and station × tan(angular error). `lane` is an optional shortcut; `gap_mm` samples, `lower_mm` also discounts sampling error. Recheck with actual fingers and moving edges. Small centerline distance can be a warning, not proof: a stream apparently ending at fingers in one view was visible continuing into the mouth from another. Verify before displacing a good hold.

### Can the operating posture supply the stroke?

Draw the initial and final contact stations on the moving part. How far is each from a rigid patch that can take the reaction? Try both wrist motion and a free digit in FK. An isolated bent finger may have a clear press but leave its neighbors too high to provide any backing. If the part must stay held, solve the gripping contacts first and keep them active.

At the **same required pad center** `x`, compare two wrists or backing contacts. Keep contact at every stage where required. Check a later reaction at the loaded pose **when due**, not just at hover. A digit can be 20 mm short at hover and have a little room after approach. Check the arm separately; an angle that fixes finger reach can lose wrist reach.

```python
P = w.tip_pose(side,Q,2,x,R)    # loaded hand Q, candidate Rotation R, index=2
links = w.fingers(side,Q,P)
spare = w.reach(links,B,span)['spare_mm']
# B=pose of region for backing tip CENTERS, full XYZ lengths span; zeros for a point
P,q,errors = w.fit_contacts(side,P,Q,{2:x,3:y})  # y=desired middle center
```

Or subtract shortest distance from finger root to the patch from total finger link length. Negative excludes that center, positive doesn't establish contact. Compare fixed and fitted shapes, `await b.probe(side,[hover,P,exit_pose])`, and sweeps of spare digits, carrier and both hands. Inspect again in measured FK. If a shaft might provide backing, measure the segment at operating height and check **lateral miss and axial gap** to a rigid surface. Neither a nearby point above it nor the same XY on the wrong side supplies reaction.

- **Isolated normal press:** pitch ~110–120°, index `[.42,0,.54,.24]` or `[.55,0,.55,.16]` rad, move the wrist. Check clearance of curled neighbors even on return. At Rz(yaw)Ry112 and the latter shape, middle root ~95 above index leaves only ~9 ideal reach below it. This isolation can be desirable.
- **Independent stroke or simultaneous reaction:** compare Ry90 with index near `[.12,0,0,0]`. Root ~9 above but farther back. At fixed palm, +.10 base rad gives ~10 down/~2 sideways vs ~3/~9 in the bent example. These are dry FK differences. Refit **all** digits: little `[1.35,0,1.4,1.2]` put joint 4 ~44 above versus ~57 **below** at the lower pitch. Don't lower a folded hand blindly. Keep holder, housing and support contacts distinct. When appropriate, seat the rigid support first and change only the operating digit. Verify the working end actually touches; a body can sit upright with that end raised.
- **Held control, squeeze or slider:** try thumb against the last three across fixed housing, index free; for side access compare index and middle on moving and fixed parts. Seat a pad in a close-fitting loop while supported if later insertion would dislodge the grip. Keep it unloaded. Test lift without activation → turn and refit → establish reaction at the required end → use the free digit. Measure both endpoints of a slide. A pad moving toward an opposed pad can work; a grip blocking the slide requires reseating on a different rigid surface, not squeezing harder.

### Save the evidence before the hand covers it

| Boundary | Check on the existing action |
|---|---|
| Untouched, clear, then **after** changing shape | Compare face center, outer boundary, slot and adjacent setting against a collar/screw or fixed stripe. Check neighboring controls through every leg (`wuji.sweep`, `wuji.box_gaps`). Route away from the face before lifting if a diagonal could depress it. Clearing once doesn't mean it stayed clear. |
| First support reaction, still free to adjust | Did the **relative** miss improve? Compare two edges for rotation. If both bodies moved together or the housing tipped, don't keep advancing the brace to hit a planned coordinate. Stop first on unexpected contact. |
| Last free | Refit fixed housing excluding the control. Save actual reaction, working end, support, aim and unloaded drift. Correct lean before input if allowed; straightening can also displace the receiver. Verify access, pad normal and unused links again. |
| First contact | Compare the moving face **to the housing**, separately from the finger. Exclude air travel. Check aim as pressure comes on. Use little extra settle if safe, then a separate sample for the rest of an intended hold. A brief signal may vanish. |
| Continuing load, then required return | Check further relative change, target effect and continuous overlap. Keep a required depression continuous. If other digits must steady the housing, retain the working finger's **command**, not its deflected reading. Recheck actual engagement. A plateau can follow real travel. |

With measured states s0,s1, world housing poses A,B, forward n in housing axes, and the same independent control mark in world metres:

```python
p,q = s0[side],s1[side]
r = w.advance(side,2,(p['palm'],p['hand']),(q['palm'],q['hand']),n,frames=(A,B))
t = b.travel(edge0,edge1,n,frames=(A,B))
```

Compare `r['net_mm']` with `1000*t['along_m']`, not demanded depth. Or dot `B.inv().apply(edge1)-A.inv().apply(edge0)` with unit n. On pivots use the same radius. For the digit, carry the old local tip by the new measured palm, then add the effect of actual finger change. Check the distal shaft too (`distal=.5` halfway from last joint to tip); same fraction at both times. Keep full quaternion precision. A pad can move >20 from hover for ~10 of face motion. In one curl, ~5 retreat plus ~15 finger travel gave ~10 net, matching the edge. Next ~5 each way left both still. A further 8 of wrist demand on a different input gave <1 net. Don't add depth on that evidence.

**If aim matters:** a center shift under 2 mm has accompanied ~3° turn and ~27 mm change downrange. Refit a separate unused edge. One unchanged interval before contact can already drift as much as one afterward. Compare matched time intervals where safe, not a fixed lead or presumed settling. A trim invalidates an old baseline. On reversible work, ease only as needed with support retained, remeasure then correct observed offset (`precision-contact`). After two unproductive changes, choose another visible point, support or posture before trying again; only if another input is allowed.

**If the part is hidden:** check predicted pixel motion from a side view (`rgb-survey`), including whether the entire distal link masks the strip. On a slope compare guide direction with visible normal. Compare moving minus fixed marks against free-to-free variation, a second strip and different color cutoffs. Subpixel separation, shifting glints, motion shared by both edges or a change as large before contact are unresolved. A face visible again at a different depth may already have operated. Finger lag tripling at constant depth isn't a stroke measurement.

### Ordered, counted or one-shot

- Register a row by centers and face normal, not a world XY grid. Brace a rigid edge at two separated points if required; remeasure after bracing. Several mm of shift matters. A tilt changes other contact positions even when the active finger tracks. Check continuous brace load.
- Approach, down, clear as separate actions. Small key example ~.2 s each way plus short settle; budget travel between keys. Check normal depth, **digit unload and key return separately** before crossing or counting another permitted tap. A smaller lag can work where deeper demand didn't. Two loads needn't mean two registered strokes. For repeated closures observe full reopening; a quick retry can start half shut.
- Resolve entry errors **before** a final activation. Check for premature operation during transport. Only if reset is permitted and needed, ease the operator on a supported body and verify real reset before a new input. If one shot may have occurred, **no test, top-up, mode change or retry**. A display can look unchanged after start. A signal alone doesn't call for release. Withdraw as required and check the timed effect without extra input.

### Verify the destination

See the path at onset, the actual receiving surface under load, and the interior after required clearance. Contrast a baseline patch, an alternate view, and the first unobscured view. Trace the leading edge to its **intersection with the moving destination**. The same number of colored pixels can fall near an edge or well inside in projection. Neither proves depth or quantity. An indicator isn't delivery, and an unchanged surface can reflect a miss or occlusion. If output preceded the squeeze, don't credit the squeeze. If it appears after a support shift, that doesn't show more stroke.

For a pour, plan the tilt around the measured outlet, then **measure both landing points** if operating two sides. Outlets aligned within a few mm still produced misses over 70. On reversible continuous flow, express the observed landing in the current palm frame, estimate a short paired correction and immediately recheck. The offset changes with attitude. Don't apply that remedy to an uncertain counted input. For timed simultaneous work start counting at **observed** onset on each side; verify overlap, mechanical stroke, hold and required return. A loaded endpoint doesn't cover the interval. If still active, name the missing effect and check it or identify the blocker, not just the visible motion.
