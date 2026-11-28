---
name: kitchen-doors-drawers
description: Open and close side-hinged doors (cabinet, fridge, microwave), bottom-hinged doors (dishwasher, oven, toaster oven), drawers (incl. handle-less crispers) and racks (pull out, push in) with the PandaOmron - parking by planning the whole arc offline (K.plan_arc), hinge and door-angle measurement, handle grasps, K.rotate_about, K.orbit_about.
---
# Doors, drawers, racks

## Facts (verified over several tasks)
- Success fires on the fixture's state in contact once the LAST condition holds: mid-sweep or mid-push of the last
  door in five open/place/close and reset tasks (a withdrawal + 1 s wait fired nothing); a rack pulled OUT, after the
  gripper opened. Wrap gestures in `try/except EpisodeEnded`. "The cabinet"/"doors" = every door; "door" = a single-door
  cabinet. Plan open AND close at the first look (seen once: a door left to the end of a 3-item task never closed).
- Park by planning (0 s sim): `qs, done = K.plan_arc(q_grasp, hinge, axis, angle, torso, keep_hand=...)` over base
  offsets (lateral +-0.2 m, hinge side too), torso, pitch, approach yaw, closing sign (`R` vs `R @ diag(-1,-1,1)`: 83 vs
  37, 95 vs 12-75, 65 vs 15-42 deg; three tasks); <= ~40 plan_arc calls per exec (60-96 hit the exec limit, four tasks). It sees no
  scene: test `K.link_points(q, torso)` per step against the door segment. Seen once: 2 cm drive drift cut 91 to 28 deg - re-plan.
- Hinge: face plane, 1.5-3 cm inside the hinge-side seam (six tasks); `track=` + `K.fit_circle` over a full arc agreed
  within 1-2.5 cm (a lagging pull skews it: use the face point equidistant from the bar seen closed and open).
- Door angle: banded line fit of a face seen broadside (3 cm band, then 8 mm). `K.door_angle` returns (angle, count,
  top5) with the absolute hinge->free-edge bearing: opening = |theta - theta_closed| wrapped to +-180 deg; it latched onto the
  carcass and a neighbour panel (two tasks) - pass zband/s_range covering only the door, check `K.topdown_png`.

## Side-hinged doors: open
- Bar grasp (eight tasks): torso 0.3-0.34, pitch 30-40 deg down (microwave 20; pitch 20 reached a cabinet arc at 3 of
  12 offsets), `K.elbow_up_seed`, fingers closing horizontally across the bar; pre-grasp 0.10 m back, line in at
  0.1-0.15 m/s to bar front + 1.2-1.7 cm (stalling at the bar front is fine), close 0.6 s. Planned parks: bar 0.53-0.75
  m ahead; cabinets 0.1-0.18 m beside the arm base away from the hinge, a microwave 0.05 m toward it, fridges ahead.
- `K.rotate_about(hinge, [0, 0, 1], a, 5-7, track=tr, partial=True)` (a in rad, > 0 with the hinge on the robot's right): arm-only
  83-95 deg on cabinets and a microwave, 82-89 on French fridge doors (two tasks); a wide single door 72, then
  `await K.hold()` + `K.orbit_about(hinge_xy, a_rest, 5.0)` added 22-25. angle_deg is the plan: re-measure the door.
- French doors: an item behind the seam needs BOTH doors open (reaching past a closed one hit it, two tasks); grid an
  approach yawed 35 deg toward the seam (85-89 deg). Seen once: a square-on horizontal pinch jammed on the paired bar.

## Releasing a door handle (five tasks)
- The arm ends at its reach limit (a straight back-off failed in four tasks). Open 0.5 s, `K.hold()`, slide the BASE
  4-7 cm along -approach (`K.drive_by`), check the TCP moved, drive the base straight back until the hand is >= 0.15 m
  behind the free edge, only then move the arm (`K.move_path` with P, links below the door bottoms).
- Arm-first retracts swept released doors shut (82->44, 97->58), an arm strafing past one pushed it 90->9 (three
  tasks; `K.clearance` had passed at +1-4 cm). Driving off -approach, fingers round the bar, stalled the base (two).

## Side-hinged doors: close by pushing the outer face (five tasks)
- Arm base on the door's outer side, free edge >= 0.25 m ahead; closed fist (an open hand hooked a handle), closing
  axis vertical (along the door passed 4-9 mm from handles), approach yawed 20-55 deg toward the face, contact at
  0.65-0.8 of the width from the hinge, start 2-3 cm off the face via `K.move_path([via 0.12-0.22 m off, start], P=P)`
  round the free edge. Seen once: regrasping the handle and reversing the arc stalled at 41 deg.
- `K.rotate_about(hinge, [0, 0, 1], a, 3-4.5, keep_hand=True, partial=True)`, |a| (rad) = open angle + 6-8 deg (only
  +3.5 deg left a door 3.6 deg open); stalling short = door at its frame. No end: 7-8 deg more in 1 s, or a fist push at the free edge/seam to face
  + 1-1.5 cm (fired after flat-reading sweeps). Leave by base -x or lift 5-6 cm: a hand by a handle re-opened a door.
- Door in a slot/pocket or above the shoulder: from below, closed fingers up (`K.rot_axes([0, 0, 1], ...)`), tilted
  0-27 deg to the outer side, rise to 3-7 cm finger overlap, same sweep, then the seam push (three tasks).
- Several doors: survey 360 deg first (a third of the open doors were behind the start; a one-sided survey failed).
  A door stalled far from closed is blocked: test EACH door in its CLOSING direction (sweep the blocker toward its
  frame, or ease the stalled one open and pull the blocker's free edge) before calling it a deadlock.

## Bottom-hinged doors (dishwasher, oven, toaster oven)
- Open (three tasks): pinch the bar, rotate about the bottom hinge gripping; dishwasher and wall oven fired at 30-35
  deg, a toaster oven needed 71-80 (plan >= 90). Level hand for low bars, 30 deg down (closing axis in the vertical
  plane, `K.elbow_up_seed`) for bars near or above the arm base; grasp 0.6-0.68 m ahead.
- Close (four tasks): ~30 deg open - fist, hand 45 deg forward-down, 8 cm push from 10-12 cm before the top edge to the
  closed plane + 2.5 cm. 66-80 deg - level hand under the bar or fingers 1.5 cm under the free edge, `keep_hand=True`
  arc by open angle + 6-11, push 3 cm more; free edge 0.36-0.47 m ahead of the arm base.

## Drawers and racks
- Open by the bar (three tasks): level pinch, flipped wrist, torso 0.15, handle ~0.58 m ahead (via 0.2 m back under the
  lip); arm line 0.3 m (`correct=0`, got 0.23-0.30), `K.hold()`, `K.drive_by(dx=-0.2, vmax=0.25)` gripping = ~0.47 m.
  Without the base leg 0.17 m. Leave by a short line back + one checked joint move (straight rises broke posture).
- Compare the item's far end with the counter/shelf edge (`K.face_png(view="side")`); under the overhang (four tasks)
  pull further by the front panel: hand down behind it below its top, line toward the robot <= 0.1 m/s, `correct=0,
  max_err=None` (0.12-0.18 m), or pinch its top edge + base back 0.2 m. Grasps near the front or under the lip: tilt
  20-40 deg toward the robot (link6 ~9 cm behind a hand-down TCP; clearance is blind under lips; two tasks).
- Close (two tasks): push start >= 0.5 m from the arm base; `K.planar_ik(p, 55-60, torso=h)` per waypoint, the hand's wide side
  flat (j7); push below the handle from 8 cm before to the face + 2 cm. Closed crisper: pinch the rim tilted 27 deg
  toward the fridge, pull 8 cm by arm, check it moved, `K.drive_by(dx=-0.4, vmax=0.25)` holding.
- Rack OUT: pinch the front edge, pull to the stall, `K.hold()`, open, `K.retreat()` (food on a wire rack: fingertips
  on the wires 2 cm behind the front bar, pull 4 cm below contact). Rack IN (two tasks): fist on the front lip, yaw
  along the slide, pitch 40 (rolled by pi under a lip) or 80->46 under a panel, `K.planar_ik` per 1 cm (<= 0.055 rad).
