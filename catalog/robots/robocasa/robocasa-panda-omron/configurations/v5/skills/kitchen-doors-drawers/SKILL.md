---
name: kitchen-doors-drawers
description: Open, keep open and close side-hinged doors (cabinet, fridge/freezer, microwave), bottom-hinged doors (dishwasher, oven, toaster oven), drawers (incl. handle-less crispers) and racks (pull out, push in) with the PandaOmron - parking by planning the whole arc offline (K.plan_arc), hinge and door-angle measurement, handle grasps and releases, K.rotate_about, K.orbit_about.
---
# Doors, drawers, racks
## Facts (verified over several tasks)
- Success fires on the fixture's state once the LAST condition holds: mid-sweep/mid-push of the last door (ten tasks; a
  0.5 s wait after an arc fired nothing, a 3 cm push did); a rack fired mid-pull gripping or after opening. Seen once:
  place + close fired only on the 0.3 m withdrawal. Wrap gestures in `try/except EpisodeEnded`. "The cabinet"/"doors" =
  every door. Plan open AND close at the first look; close only after the last item is in (a door shut first blocked it).
- Park by planning (0 s sim): `qs, done = K.plan_arc(q_grasp, hinge, axis, angle, torso, keep_hand=...)` over base offsets
  (lateral +-0.3 m, both sides), torso, pitch, yaw, closing sign (`R` vs `R @ diag(-1,-1,1)`: 83 vs 37, 95 vs 12-75 deg);
  <= ~40 calls per exec, K.ik(fallback=False) (six tasks timed out). Sees no scene: test `K.body_points` vs door/neighbour.
- Hinge: face plane, 1.5-3 cm inside the hinge-side seam (`track=` + `K.fit_circle` agree to 1-2.5 cm). `K.door_angle`
  (opening = |theta - theta_closed|) latched onto carcass/neighbour panels: pass zband/s_range, check `K.topdown_png`.
## Keep open doors open (15 tasks shut or knocked doors, 17 episodes)
- Open side-hinged doors swing freely and coast: a partial push to open a route ran fully shut with the item inside;
  2-4 rad joint moves, an elbow leaning on a door, drives/turns with the arm out, a tucked hand or held item passing the
  free edge or touching door bins shut doors. `K.clearance` each joint move on a fresh cloud with door points kept; turn
  >= 0.6 m from free edges, arm tucked; constant-heading legs past an edge, hand + item >= 0.15 m clear; push a door
  only all the way, last; re-capture the cloud after any door moved (an old-cloud put-down jammed and dropped).
## Side-hinged doors: open
- Bar grasp: fingers closing horizontally, pre-grasp 0.10 m back, line in 0.1-0.15 m/s to bar front + 0.8-1.7 cm, close
  0.6 s. Grid torso 0.15-0.34 x pitch 20-50 with the parks (cabinets 83-95 deg at 0.3-0.34/30-40, microwave pitch 20;
  fridges 72-105 at 0.15-0.3/30-50 where 0.3/40 gave 4-39, five tasks), seeds `K.elbow_up_seed` and `K.level_seed`.
- Parks: bar 0.53-0.75 m ahead; cabinets: bar 0.1-0.18 m beside the arm base away from the hinge (microwave 0.05 toward);
  fridges: base 0.25-0.3 m to the hinge side of the bar or facing along the face (square-on gave 0-19 deg, three tasks).
- Verify the grip first: a line-in stalled beside the bar, a push that moved the door off, a regrasp above the bar top all
  closed on air and rotate_about still reported its target (three tasks). Door load = lag >= 0.1 rad (~0.01 = empty).
- `K.rotate_about(hinge, [0, 0, 1], a, 5-7, track=tr, partial=True)` (rad, > 0 with the hinge on the right): 83-95 deg
  on cabinets/microwave, 72-93 on fridges. Widen: `await K.hold()` + `K.orbit_about(hinge_xy, a_rest, 5.0)` (+22-25,
  reached 90 where the arm hit a limit), or hand round the free edge >= 0.24 m inside + `K.drive_by` forward (+25-30, once).
- French doors, item at the seam: the door that leaves the base route free >= 72 deg + approach yawed 35-45 deg past the
  seam (two tasks); both doors when the item lies behind the closed one (two tasks).
- A corner door beside a perpendicular cabinet/tall unit stops at 45-71 deg though plan_arc gives more (two tasks); once
  fingers up pushing its bottom edge from below widened it 37 deg in 4 s. A 90-deg door hides its hinge-side neighbour.
## Releasing a door handle (seven tasks)
- The arm ends at its reach limit: open 0.5 s, `K.hold()`, free the fingers with the BASE (`K.drive_by` 4-7 cm along
  -approach or 7 cm sideways along the bar), check the TCP moved, back until the hand is >= 0.15 m behind the free edge,
  then move the arm (`K.move_path` with P). Arm back-offs wedged fingers (five tasks); arm-first retracts swept doors shut
  (82->44, 90->9); twice an arm-only 4.5 cm back + slide along the inner face to the free edge kept fridge doors open.
## Side-hinged doors: close by pushing the outer face
- Closed fist, closing axis vertical, approach yawed 20-60 deg into the face, start 2-3 cm off it via `K.move_path([via
  0.12-0.22 m beyond the free edge, start], P=P)`, contact ~0.7 of the width = hinge to the opposite seam (door points
  include bins/handle; contact at 0.94-0.97 missed: free-space lag). Base on the outer side, free edge >= 0.25 m ahead;
  fridge/freezer doors open along the robot's sides: from in front, backed 0.25-0.45 m, fist round the edge (four tasks).
- `K.rotate_about(hinge, [0, 0, 1], a, 3-5, keep_hand=True, partial=True)`, |a| = open + 6-8 deg (+3 left 4-7 deg, two
  tasks); stall short = at the frame. No end: 7-8 deg more, or a fist push at the free edge/seam to face + 1-1.5 cm (three
  tasks). Arc out of reach: back 3 cm, re-yaw, push the rest (once). Leave by base -x or lift 5-6 cm (hands re-opened doors).
- Wall-cabinet doors above the shoulder: the same outer push (yaw 50-60, 0.27-0.40 m from the hinge) 3/3; from below
  (fingers up) failed 3/3 there and under a low microwave door, worked on high over-the-range doors: only if blocked.
- Several doors: survey 360 deg first. A door stalled far from closed is blocked: test each door in its CLOSING direction.
## Bottom-hinged doors (dishwasher, oven, toaster oven)
- Open: level pinch, closing axis vertical (pitch 25 landed on a dishwasher bar top), grasp 0.6-0.68 m ahead, rotate
  about the bottom hinge gripping. Dishwasher fired at 30-35 deg and STOPS at 33-38 (pushing on lost 31 s, two episodes);
  wall oven fired at ~35; toaster oven needed 71-80 (plan >= 90). A rack slides out over the door at >= ~60 deg.
- A released oven door falls to its rest (~60-68 deg) onto the hand: pinned 15-18 s (three episodes; 12 deg + release
  opened it). Before opening plan the exit: open, ONE line 6 cm along -approach + 3 cm up, or rotate the hand 35 deg
  about the bar, then back 10 cm. A hand rising under the outer face shuts it (once).
- Close ~30 deg: fist, hand 45 deg forward-down, 8 cm push from 10-12 cm before the top edge to closed plane + 2.5 cm.
- Close 66-80 deg (four tasks): level hand under the bar or fingers 1.5 cm under the free edge, `keep_hand=True` arc of
  open + 6-11, push 3-4 cm more; free edge 0.30-0.47 m ahead. Plan first: where plans fell short (4-31 deg) the lift
  failed, the door fell back; whole-body worked: level hand 8 cm under the free edge, `K.torso_to(0.34, block=False)` +
  `K.drive_to` forward at vmax 0.12, arm push 0.15 m (once). Food inside: wrist view level over the door's top edge (once).
## Drawers and racks
- Open by the bar (five tasks): level pinch, flipped wrist, torso 0.15, handle ~0.58 m ahead (via 0.2 m back under the
  lip); arm line 0.3 m (`correct=0`, got 0.23-0.30), `K.hold()`, `K.drive_by(dx=-0.2, vmax=0.25)` gripping = ~0.45 m
  (0.27 when the pinch slipped: measure the front). Fallback: pinch the front top edge, arm-only 0.17 m.
- Release after the base pull (two tasks): open, TCP back to the bar height (it rose 2-2.6 cm), `K.hold()`, base back 5-8
  cm, check the front stayed, lift with `K.torso_to(0.34)`. Arm lines back stalled, open fingers dragged a curved bar.
- Item under the overhang (`K.face_png(view="side")`): pull more by the front panel, hand down behind it, line toward the
  robot <= 0.1 m/s `correct=0, max_err=None` or base back 0.2-0.25 m. Grasps near the lip: tilt 20-40 deg toward the robot.
- Close: start >= 0.5 m from the arm base (three tasks), `K.planar_ik(p, 55-60, torso=h)` per waypoint, below the handle
  to face + 2 cm. Crisper: pinch the rim tilted 27 deg, pull 8 cm by arm, `K.drive_by(dx=-0.4, vmax=0.25)` holding.
- Rack OUT: a stall at the same distance each try is a slip (level wire pinch 3/3 at 0.13-0.15 m): measure the rack.
  Hook: pitch 50 down, closing axis in the approach's vertical plane straddling the front wire/2-wire frame, pull
  0.22-0.25 m pitching 50->70 (two tasks); it stalls on the tub frame until the rack front is out; a fist between wires
  stalled. Pinch + base back slid an oven rack >= 0.42 m. Pull gripped, then `K.hold()`, open, `K.retreat()`.
- Rack IN (four tasks): fist on the front lip, yaw along the slide, pitch 40 (rolled by pi), 60->45 or 80->46 under a
  panel, or level vertical-closing fist; start >= 0.5 m from the arm base; straight line or `K.planar_ik` per 1 cm.
