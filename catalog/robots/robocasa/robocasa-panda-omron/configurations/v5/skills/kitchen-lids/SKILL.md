---
name: kitchen-lids
description: Lids, hinged heads, pans and work under overhead units with the PandaOmron - pot and pan lids (knob or bar grasp, park, re-seat, release, tilt check), the wrist under an over-the-range microwave or wall cabinet (pitch chosen by underside clearance), blender jar lids (often on although the goal never says so; K.surface_tilt, jam fixes), kettles, stand-mixer heads, lifting/tilting/dumping/rotating/shaking/sliding a pan by its handle, stirring with a held utensil.
---
# Lids, hinged heads, pans and work under overhead units
## Under an over-the-range microwave or wall cabinet (the wrist jammed in 10+ tasks)
- Measure it (torso cloud above work surface + 0.3 m, per 4 cm y band): underside = 2nd-pct z, front = 2nd-pct x;
  bands 15+ cm under their neighbours were junk (2 tasks): confirm with `K.face_png(..., view='side')`. `K.clearance`
  misses undersides (planned 1-5 cm touched in 4 tasks + 2 episodes): add U = a 2 cm grid at each band's underside
  from its front 0.4 m back (`K.slab`); require `K.clearance(qs, U, torso=h)[0]` >= 0.05 on the postures of
  `K.move_path(..., plan_only=True)`.
- A start hand under it first moves alone 0.12-0.15 m straight down and 4 cm toward the robot (4 tasks). Then straight
  lines only: joint moves swung link7 into it in 6 tasks; pass P to `K.view_from_above` (TCP 0.1 m under the camera).
- Hand-down, the wrist reaches 0.26-0.30 m above the TCP: keep the TCP >= 0.30 m under it, or tip the wrist TOWARD
  THE ROBOT: plan_only `K.rot_forward(p, yaw)` for p = 60, 55, 50, 45, 40, take the first with U clearance >= 0.05
  (tight gaps needed 40-50 in 2 tasks).
- Contact = lag that stays, TCP at one height, odom drifting: back out the way you came, never re-command. Leave toward
  the robot (release rule below), then `K.retreat(up=0)`. Seen once: driving with the hand raised under it stalled.
## Pot and pan lids (6 tasks, all solved)
- Order: lid off, park, items in, lid back; nothing registers until the lid is seated and the open hand ~0.24 m away
  (none at 0.16; fired at 0.24 in 2 tasks: legs >= 0.3 m). Knob goal: lid first, knob last (end mid-turn, 2 tasks).
- Measure under a unit from the torso cameras (a wrist view there was 2.3 cm off). Knob = top 8 mm band + `K.fit_circle`;
  TCP = knob top - 1.2 cm hand down, - 1.6 cm at `K.rot_forward(50, yaw)`, - 1.2 cm at 40; pre-pose 7 cm back, in at
  0.05 m/s, close 0.7-0.8 s, lift 3-8 cm. Bar (2 tasks) = points above the disc's top band, centre = mid of 2/98 %
  extents along/across its PCA axis; close across it, approach 15-35 deg off vertical leaning along the bar away from
  the robot (`K.rot_axes`), grip -0.3..0, TCP = bar top - 8 mm at 0.04 m/s, close 0.8 s, lift 3 cm; held = ring rose.
- Carry by translation only (same R for the re-grasp; arm only if both ends are in reach), lid bottom >= 1.5 cm over
  rim and pot handle (handles rise above the rim; 3 tasks). Park where nothing stands within lid radius + 2 cm: down
  at 0.02 m/s, correct=0, to support + hang - 1 cm (hang = grasp TCP - lid bottom), accept the stall, `K.hold()`, open.
- Rim (arm away): rim band in an annulus, median per 15-deg bin, `K.fit_circle`, refit |d - r| < 8 mm (3 tasks; plain
  fits locked on the handle, water/food bands gave half radii). Re-seat: same grasp, over the rim centre minus the
  lid-to-TCP offset, 0.012-0.02 m/s, correct=0, to the seated grasp height; a stall 4-11 mm above it = seated.
- Release a seated lid: open 0.8 s; hand tipped > 30 deg off vertical: rise STRAIGHT UP 3-5 cm first (6 cm along
  -approach at rot_forward(40) dragged it 5 cm, 11 deg: no end); nearer vertical, 3.5-8 cm along -approach (3 tasks).
- No end after the 0.3 m retreat: measure (`K.fit_plane` of the disc's wrist depth, knob xy vs rim centre): 11 deg /
  5 cm off failed, 3.2-4.5 deg / <= 1.4 cm counted (2 tasks). Fix: re-grasp with `K.axis_rot(tilt axis, tilt) @ R`,
  knob top - 1.2 cm along the tilted normal, lift 5 cm, rotate back to R, re-seat with the offset.
## Knob lid on a blender jar (6 tasks)
- Check every jar for a lid before a drop (top band fit): 4 stood open, 1 was lidded with no word in the goal. Off:
  `K.pick` hand down, TCP = max(knob top - 1.3 cm, disc top + 1.2 cm), pre 0.08, lift 0.10; park it on the counter
  beside the jar, away from targets, in reach (not needed back). Start hand under its rim: open, 6 cm aside, then rise.
- On: carry 6 cm over the rim, lower over its centre to the seated grasp height, open, move away, from ~0.2 m up
  `t = K.surface_tilt(P_wrist, rim_xy, r_rim + 0.01, rim_z - 0.01, rim_z + 0.08)`: it jammed 8-13 deg in all five
  re-seats and counts (and powers on) only below 1 deg. Fix B (2 of 2, wide low knobs): re-grasp, fingers along the
  tilt axis, lift 1-2 cm, shift 6-10 mm low-side, lower to a stall, release. Fix A (2 of 4): closed fingers 2.5 cm
  inside the high edge (high = -t["n"] xy), line 3.5 cm to the low side and 3.5 cm down. Re-measure after each.
## Kettles and electric-kettle lids
- Handles (one each): bar top-down across its PCA axis at top - 1.5 cm; arched: level across the apex at top - 6 mm;
  bail grip under a hood: pitch 60, closing across its SVD axis, grip -0.3, TCP = grip median + 8 mm along the approach.
  Measure its hang under the TCP; it sags the arm 4-19 cm (short correct=1 legs); placing it fired at landing, gripped.
- Lid (2 tasks): hinge = foot of the standing lid in a vertical slice. Close by clamping the plate, rotating hand + TCP
  about the hinge to 85 deg, 2 cm down, on to 100; or push the outer face on a hand-down arc, then `K.press(...,
  correct=1, back=0)` at 0.75 of the width out. Shut = depth bins hinge -> free edge within 1 cm (10-14 deg looks shut).
## Stand-mixer head (3 tasks)
- Hinge = foot of the head's bowl-side face at the column top (z-slices). `K.plan_arc` the park first (unplanned: 23 deg,
  joint limit; planned: 55-100). Closed hand on the outer face, `K.rotate_about(hinge, axis, a, 3-4 s, partial=True)`
  15-20 deg past closed: hand down, keep_hand=True, correct=1, or hand along the swing, keep_hand=False, correct=0.
- Empty bowl: 50 deg fired at 49. On contents it rested 6-9 deg open, shut-looking (2 episodes): compare head-top depth
  at both ends, then press near the free end, tipped hand, correct=0, 0.03-0.04 m/s, to 5-6 cm under the top (fired).
  ON = items in + dial + head closed (head last). Never carry over or work under the raised head (2 drops, 2 stalls).
## Pans by the handle (8 tasks)
- Rim: low-saturation metal points + RANSAC circle (top-band fits locked on food or the backsplash, 3 tasks). Handle =
  points beyond r + 1.5 cm just above the support (`K.objects_on` misses it; its hue may match food).
- Grasp top-down across it (`K.rot_down(handle yaw + 90 deg)`) 2-6 cm outside the rim where it leaves the body, TCP =
  handle top - 4-9 mm, or command top - 4.5 cm, correct=0, close once the palm stalls on it (`K.hold()`): level in 5
  tasks. Hinged 20-45 deg: 10-12 cm out at top - 1.1-1.5 cm, near the handle end, rim pinches (4 tasks).
- Lift 3-4 cm at 0.04 m/s: contents/rim must rise with the TCP; if it hinges, set down, re-grip closer and deeper (a
  "cannot be lifted" memo cost two episodes). Every lift and lower inside try/except EpisodeEnded.
- Flush cooktop or counter: sliding by that grip (move_path 0.12 m/s, max_err=None) counted as placing (3 of 3).
  "Tilt slightly" fired at the end of a 12 cm straight lift; cooktop-pivot tilts + set-down and a 5.5 cm lift did not
  (3 episodes). Seen once: "shake, put back" fired at landing, gripped; loaded wiggles track at ~1/3 amplitude.
- Dump: lift level, target straight ahead, tilt about the far rim (horizontal axis) with `K.rotate_about`: 71 deg left
  food in a flared pan, ~90 real (108 commanded, 4 s) dumped it 7 cm off the plate centre; `K.plan_arc` the full angle
  per base offset first (j7 stopped it at 71). Hand-placing the food never fired (4 checks). Tip only fully over the
  target (half over a rack: food on the floor). Return: lift, rotate back, carry to the grasp pose, open at grasp z.
- Seen once, rotate: `K.rotate_about(rim centre, (0, 0, 1), a, 4.5, partial=True)`; close to the base it stopped at 10-25
  deg (j4), a 0.12-0.25 m base back-off gave 120. Fired only after open + back-off.
## Stirring (2 tasks)
- Counts only with the utensil HELD, its head moving down INTO the contents: tilt 18 deg about the closing axis or 3
  circles r 3.5 cm inside, correct=0, in try/except. Level strokes on top, a static dip, a released utensil: never.
