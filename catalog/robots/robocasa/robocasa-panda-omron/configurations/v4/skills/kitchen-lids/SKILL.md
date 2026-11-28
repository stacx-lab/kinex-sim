---
name: kitchen-lids
description: Lids, hinged heads and work under overhead units with the PandaOmron - pot and pan lids (knob or bar grasp, park on a free burner, re-seat on the rim), the wrist under an over-the-range microwave or wall cabinet (tilt toward the robot, underside clearance model, leave toward the robot), blender knob lids (K.surface_tilt, jam fixes), kettles, stand-mixer heads.
---
# Lids, hinged heads and work under overhead units
## Under an over-the-range microwave or wall cabinet (the wrist jammed in 10+ tasks)
- Measure it (cleaned torso cloud above work surface + 0.3 m, per 4 cm y band): underside = 2nd-pct z, front = 2nd-pct
  x. `K.clearance` misses undersides (edge-on; planned 1-5 cm still touched in 4 tasks; next to the arm it cannot read
  below ~0.11): add U = a 2 cm grid at each band's underside from its front 0.4 m back, and require
  `K.clearance(qs, U, torso=h)` >= 0.05 on the `K.move_path(..., plan_only=True)` postures.
- A start hand under it first moves alone 0.12-0.15 m straight down and 4 cm toward the robot (4 tasks). Then straight
  lines only: joint moves swung link7 into it in 6 tasks; pass P to `K.view_from_above` (TCP 0.1 m under the camera).
- Hand-down, the wrist reaches 0.26-0.30 m above the TCP (jams in 5 tasks): keep the TCP >= 0.30 m under it, or tilt
  30-35 deg off vertical, wrist leaning TOWARD THE ROBOT, out past the front (`K.rot_forward(55-60, yaw)`; 3 tasks).
- Contact = lag that stays, TCP at one height, odom drifting: back out the way you came, never re-command. Leave toward
  the robot before rising: 5 cm along -approach, then `K.retreat(up=0)` (hand within 45 deg of down: horizontal legs).
## Pot and pan lids (3 tasks, all solved)
- Order: lid off, park on a free burner, items in, lid back; nothing registers until the lid is back and the open hand
  left (none at 0.16 m, fired by 0.38 m: `K.retreat(min_dist=0.4)`). With a burner-knob goal: lid first, knob turn last.
- Measure under a unit from the torso cameras (within 1-3 mm; a wrist view there was 2.3 cm off): knob = top 8 mm band
  + `K.fit_circle`; bar = points above the lid disc's top band, centre = mid of 2/98 % extents along/across its PCA axis.
- Knob: TCP = knob top - 1.2 cm hand down, - 1.8 cm with `K.rot_forward(60, yaw)`; pre-pose 7 cm back, in at 0.05 m/s,
  close 0.7 s, lift 3-8 cm. Seen once (2 grasps), bar: closing across it, approach 35 deg off vertical, its horizontal
  part 20 deg off the bar axis toward the far side (`K.rot_axes`); grip 0.0 so the low finger clears the dome; TCP =
  bar top - 8 mm at 0.04 m/s, close 0.8 s, lift 3 cm; held = the lid ring rose.
- Carry and park by translation only (same R for the re-grasp), lid bottom >= 1.5 cm over rim and pot handle (higher
  than the rim; 2 tasks). Park where nothing stands within lid radius + 2 cm: down at 0.02 m/s to support + hang +
  0.5 cm (hang = grasp TCP - lid bottom), accept the stall, `K.hold()`, open, leave.
- Rim (arm away): rim-height band in an annulus, median per 15-deg bin, `K.fit_circle`, refit |d - r| < 8 mm (a plain
  fit locked on the handle; 2 tasks). Re-seat: same grasp, lower over the rim centre at 0.015-0.02 m/s to the seated
  grasp height (start grasp TCP or rim + hang); a stall within 5 mm = seated. No tilt check: 1.4 cm off, 4.5 deg counted.
## Knob lid on a blender jar (5 tasks)
- Jars in add-item tasks stood open in four tasks. A start hand under the lid's rim: open, 6 cm sideways, then rise
  (rising first tipped a lid 23 deg). Grasp hand down, TCP = max(knob top - 1.3 cm, disc top + 1.2 cm), close 0.6 s,
  lift 0.10. On: carry 6 cm over the rim, lower over its centre to the seated grasp height, open, move away, from ~0.2 m
  up `t = K.surface_tilt(P_wrist, rim_xy, r_rim + 0.01, rim_z - 0.01, rim_z + 0.08)`: it jammed 8-13 deg in all five
  re-seats and counts (and powers on) only below 1 deg. Fix B (2 of 2, wide low knobs): re-grasp, fingers along the
  tilt axis, lift 1-2 cm, shift 6-10 mm low-side, lower to a stall, release. Fix A (2 of 4): closed fingers 2.5 cm
  inside the high edge (high = -t["n"] xy), line 3.5 cm to the low side and 3.5 cm down. Re-measure after each.
## Kettles and electric-kettle lids
- Seen once each: bar handle top-down across its PCA axis at bar top - 1.5 cm; arched handle level across the apex at
  apex top - 6 mm (self-aligns within 25 deg); a kettle sagged the arm 4-19 cm (short correct=1 legs); hung from a lid
  knob it fell in a strafe at accel 0.3 (move it by arm, or `K.carry_to` with ref_px).
- Lid (2 tasks): hinge = foot of the standing lid in a vertical slice. Close by clamping the plate, rotating hand + TCP
  about the hinge to 85 deg, 2 cm down, on to 100; or push the outer face on a hand-down arc, then `K.press(...,
  correct=1, back=0)` at 0.75 of the width out. Shut = depth bins hinge -> free edge within 1 cm (10-14 deg open looks shut in RGB).
## Stand-mixer head
- Hinge = foot of the head's bowl-side face at the column top (z-slices; 2 tasks); `K.plan_arc` first. Close (2 tasks):
  closed hand on the outer face, `K.rotate_about(hinge, axis, a, 3.0)` 15-20 deg past closed: hand down, wide side
  along the hinge, keep_hand=True, correct=1 (measured open angle + 15-20 deg), or hand along the swing 0.2 m above the
  hinge, keep_hand=False, correct=0, torso 0.25 (50 deg fired at 49). Wrist turn at a via 0.2 m out, in at <= 0.12 m/s.
- One task, 2 episodes: ON needed the dial turned AND the head closed (head last). Items beside the open head: tilt
  30-45 deg, wrist away. Seen once, open: closed fingers pitched up 25 deg into the free end's face, 2-4 cm preload,
  rotate hand + TCP ~110 deg about a hinge guessed rear and low; push along the approach, never across the fingers.
