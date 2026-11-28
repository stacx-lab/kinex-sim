---
name: kitchen-doors-drawers
description: Open, keep open and close side-hinged doors (cabinet, fridge/freezer, microwave), bottom-hinged doors (dishwasher, oven, toaster oven), drawers (incl. handle-less crispers) and racks (pull out, push in) with the PandaOmron - parking by planning the whole arc offline (K.plan_arc), hinge and door-angle measurement, handle grasps and releases, K.rotate_about, K.orbit_about.
---
# Doors, drawers, racks
## Facts (verified over several tasks)
- Success fires on the fixture's state once the LAST condition holds: mid-sweep/mid-push of the last door (ten tasks; a
  0.5 s wait after an arc fired nothing, a 3 cm push did); racks mid-pull or after opening. Wrap gestures in `try/except
  EpisodeEnded`. "Doors" = every door. Plan open AND close at the first look; close only after the last item is in.
- Park by planning (0 s sim): `qs, done = K.plan_arc(q_grasp, hinge, axis, angle, torso, keep_hand=...)` over base offsets
  (both sides), torso, pitch, yaw, closing sign (`R` vs `R @ diag(-1,-1,1)`: 83-95 vs 4-75 deg, four tasks); <= ~40 calls
  per exec, K.ik(fallback=False). It sees no scene: test `K.body_points` vs door, neighbours, counter (two tasks).
- Hinge: face plane, 1.5-3 cm inside the hinge-side seam (`track=` + `K.fit_circle` agree to 1-2.5 cm). `K.door_angle`
  (opening = |theta - theta_closed|) latched onto carcass/neighbour panels: pass zband/s_range, check `K.topdown_png`.
- Did it move? NOT by lag (0.014-0.016 rad while doors opened 92-93 deg and a toaster-oven door 13 deg, two tasks = an empty
  slip), not by rotate_about's printed angle (72.6 vs 41-48 real, once), not by the wrist view (turns with the hand).
  Use cloud points: `K.door_angle`; bottom-hinged: torso-cloud face x per 1-2 cm z band before/after (< 5 mm = no).
## Keep open doors open (20 tasks shut or knocked doors, 22 episodes)
- Open side-hinged doors swing freely and coast: partial pushes, 2-4 rad joint moves (90->25 deg), an arm pre-posed before
  parking, an elbow on a door, drives/turns with the arm out, a hand or held item passing the free edge or bins shut them.
  `K.clearance` each joint move on a fresh cloud with door points; turn >= 0.6 m from free edges, arm tucked; hand + item
  >= 0.15 m clear of edges; push a door only all the way, last; re-capture the cloud after any door moved.
- Doors open along the base sides: the tucked arm is inside their span - back straight out past the edges before any
  strafe/turn/j1 swing (4 hits, once); hidden bins: add `K.slab`s before planning reaches (link stalls, three tasks).
## Side-hinged doors: open
- Bar grasp: fingers closing horizontally, pre-grasp 0.10 m back, line in 0.1-0.15 m/s to bar front + 0.8-1.7 cm, close
  0.6 s. Grid torso 0.15-0.34 x pitch 20-50 (cabinets 83-95 deg at 0.3-0.34/30-40, microwave pitch 20; fridges 72-105 at
  0.15-0.3/25-50), seeds `K.elbow_up_seed`, `K.level_seed`. Closed on air (beside/above the bar) still "reached" (3 tasks).
- Parks: bar 0.53-0.75 m ahead; cabinets: bar 0.1-0.2 m beside the arm base away from the hinge (93 vs <= 66 deg toward;
  microwave 0.05 toward); a 2nd door pulled from the 1st door's park ended at 40-48: re-park. Fridges: plan BOTH sides of
  the bar - one gave 71-95 away from the hinge vs 4-38 hinge side (3 episodes), others 72-93 hinge side; square-on 0-19.
- `K.rotate_about(hinge, [0,0,1], a, 4-7, track=tr, partial=True)` (rad, > 0 hinge on the right): 83-95 deg cabinets,
  72-93 fridges. Widen: `await K.hold()` + `K.orbit_about(hinge_xy, a_rest, 5.0)` (+22-52), or a hand round the edge.
- French doors, item within ~10 cm of the seam: open BOTH (~16 s each), park between them (the base passes under the door
  bottoms); one door + a reach past the seam hit the closed door (two tasks). Items clear of the closed door: one door.
- Side-by-side fridge doors (seen once): twin seam bars 1.5 cm apart (grasp yawed 25 deg toward the seam: 91 deg);
  released, they sprang back to 33-35 deg in 0.5 s; a rolled fist inside + `K.rotate_about(keep_hand=True)` held ~73.
- A corner door beside a perpendicular unit stops short of what plan_arc gives: measure the stop (two tasks; once a
  fingers-up push on its bottom edge opened it further). A 90-deg door hides its hinge-side neighbour.
- Release (nine tasks): open 0.5 s, `K.hold()`, free the fingers with the BASE (`K.drive_by` 4-7 cm along -approach or 7
  cm along the bar), check the TCP moved, back until the hand is >= 0.15 m behind the free edge, then `K.move_path` with P.
  Arm back-offs wedged fingers (five tasks), arm-first retracts swept doors shut (82->44, 90->9).
## Side-hinged doors: close by pushing the outer face
- Closed fist, closing axis vertical, approach yawed 20-60 deg into the face, start 2-3 cm off it via `K.move_path([via
  0.12-0.22 m beyond the free edge, start], P=P)`, contact ~0.7 of hinge-to-seam (0.94-0.97 missed). Base on the outer
  side, free edge >= 0.25 m ahead; fridge doors along the robot's sides: backed 0.25-0.45 m, fist round the edge.
- `K.rotate_about(hinge, [0, 0, 1], a, 3-5, keep_hand=True, partial=True)`, |a| = open + 6-8 deg; stall short = frame.
  No end: 7-8 deg more (seen once: open + 15), or a fist push at the free edge/seam to face + 1-3 cm (four tasks).
- Wall-cabinet doors above the shoulder: same outer push (yaw 50-60, 0.27-0.40 m from the hinge) 3/3, from below 0/3.
  Several doors: survey 360 first; one stalled far from closed is blocked - test each in its CLOSING direction.
## Bottom-hinged doors (dishwasher, oven, toaster oven)
- Dishwasher/wall oven: level pinch, closing vertical, grasp 0.6-0.68 m ahead, arc about the bottom hinge gripping.
  Dishwasher fires at 30-35 deg, STOPS soon after (measure it); wall oven ~35; a rack slides out over it at >= ~60.
- Toaster oven: starts too close - back 0.18-0.28 m (three tasks). Measure the bar at 0 s (near-x per z band + top
  profile: proud depth) and the gap behind it FROM THE APPROACH DIRECTION (a knob panel above left 4 mm; the collision
  bar sat ~5 mm under its picture). Level vertical-closing pinches slid off with zero lag (5 episodes, 3 tasks).
  - Gap >= ~2.5 cm (2/2, two tasks): top-down hook, hand down tilted 15-20 deg toward the oven, closing along the door
    normal, rear finger in the gap ~1 cm under the bar; pre-pose 8 cm above, line down 3 cm at 0.05 m/s, close (TCP
    pulled toward the face = caught); 15-20 deg test arc, check the face, rest partial in 4-6 s -> 78-85 deg.
  - Gap <= ~1 cm or none (~zero handle friction: pinches, hooks, plain presses, slow pulls, base pulls never moved it):
    closed fist pressed DOWN past the bar (~16 cm commanded depth) then dragged toward the robot fast (12 cm in 0.6 s)
    opened it 12-14 deg (2 episodes, 2 scenes); then fist in the gap behind the tilted top, `K.plan_arc(...,
    keep_hand=True)` widened it (keep_hand=False broke posture), and a press down on the inner face laid it open.
- Toaster-oven success needs 71-80 deg (plan >= 85-90; the counter stops it: measure it). Released doors fell back onto
  the hand (three episodes; one at the counter stop stayed, once): exit = ONE line 6-10 cm along -approach (+3 cm up).
- Close ~30 deg: fist, hand 45 deg forward-down, 8 cm push from 10-12 cm before the top edge to closed plane + 2.5 cm.
- Close 66-80 (six tasks): rack in first; flipped-wrist level hand under the bar/free edge, `keep_hand=True` arc open +
  6-11, free edge 0.30-0.51 m ahead. Short arcs (~30 deg short; plans 4-31): finish by a straight line (twice) or
  `K.torso_to(0.34, block=False)` + `K.drive_to` vmax 0.12 (once); a hanging handle: side lift ~11 deg first (once).
## Drawers and racks
- Open by the bar (five tasks): level pinch, flipped wrist, torso 0.15, handle ~0.58 m ahead (via 0.2 m back under the
  lip); arm line 0.3 m (`correct=0`, got 0.23-0.30), `K.hold()`, `K.drive_by(dx=-0.2, vmax=0.25)` gripping; measure the
  travel from the front (less when the pinch slipped). Fallback: pinch the front top edge, arm-only 0.17 m.
- Release after the base pull (two tasks): open, TCP back to the bar height (it rose 2-2.6 cm), `K.hold()`, base back 5-8
  cm, check the front stayed, lift with `K.torso_to(0.34)`. Arm lines back stalled, open fingers dragged a curved bar.
- Item under the overhang (`K.face_png(view="side")`): pull more by the front panel, hand down behind it, line toward the
  robot <= 0.1 m/s `correct=0, max_err=None` or base back 0.2-0.25 m. Grasps near the lip: tilt 20-40 deg toward the robot.
- Close: start >= 0.5 m from the arm base (three tasks), `K.planar_ik(p, 55-60, torso=h)` per waypoint, below the handle
  to face + 2 cm. Crisper: pinch the rim tilted 27 deg, pull 8 cm by arm, `K.drive_by(dx=-0.4, vmax=0.25)` holding.
- Rack OUT: a stall at the same short distance each try = slip (wire pinch 3/3); at full travel = end stop (re-read odom).
  Oven: hook pitch 50 down straddling the front wire, pull the measured travel pitching 50->70 (two tasks). Toaster-oven
  racks (under the open door): rolled front-edge pinch (pitch 15-30, roll ~40) 2/2, front-bar pinch 1/1, finger through
  the fence 1/1; seen once each: a U loop pulled by the hand closed on it, a loopless rack by fist press 2.5 cm + 18 cm
  drag. Little room above a rack inside (two tasks): pull it out (it counts); place on the part outside the face (once, 2/2).
- Rack IN (six tasks): fist on the front lip, yaw along the slide, `rot_forward(30-40)` (or rolled by pi); start >= 0.5 m
  from the arm base (j4 limit closer); line in the measured travel, 2.4-2.8 s (1 cm short counted); hold, `K.retreat()`.
