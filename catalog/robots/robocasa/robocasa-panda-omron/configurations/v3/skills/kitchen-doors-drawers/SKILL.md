---
name: kitchen-doors-drawers
description: Open and close side-hinged doors (cabinet, fridge, microwave), bottom-hinged doors (dishwasher, oven, toaster oven), drawers (incl. handle-less crispers) and racks (pull out, push in) with the PandaOmron - parking by planning the whole arc offline (K.plan_arc), hinge and door-angle measurement, handle grasps, K.rotate_about, K.orbit_about.
---
# Doors, drawers, racks

## Facts (verified over several tasks)
- Success fires on the fixture's state during the motion, still in contact (doors, drawers, rack push-in); a rack
  pulled OUT fired only after the gripper opened. In tasks mixing doors with placements the end came after the hand
  withdrew - finish with a withdrawal and a 1 s wait. Wrap gestures in `try/except K.EpisodeEnded`.
- Measure the start state (doors were already open, drawers already out); read the wording literally ("doors" = all
  doors of one double cabinet, "door" = a single-door cabinet; a door opened 90 deg looks like a side panel).
- Park first, by planning: `qs, done = K.plan_arc(q_grasp, hinge, axis, angle, torso, keep_hand=...)` costs no sim
  time; compare park offsets, torso heights, hand pitches and closing-axis signs (`R` vs `R @ diag(-1,-1,1)`) and keep
  the one reaching the needed angle with joint margin. The start pose was too close for every door and drawer task;
  0.12 m too far cut a toaster-oven arc from 92 to 36 deg. Move the base and the arm in separate steps.
- Hinge: on the face plane 1-1.5 cm inside the hinge-side seam (cabinets, ovens); confirm with a tracked handle path
  (`track=`) whose radius stays constant. Short (<= 25 deg) circle fits were off 4-20 cm in 3 of 5.
- Door angle: banded line fit of a face seen broadside (3 cm band, then 8 mm; opposite torso camera, or the wrist
  looking up under high doors); near-flat bottom-hinged doors as z = a + b*x per x-bin, steep ones as x = a + b*z.

## Side-hinged doors
- Open by the vertical bar (six tasks): handle about 0.2 m beside the arm base on the side away from the hinge; torso
  0.3-0.34 for high handles; fingers closing horizontally across the bar, `K.elbow_up_seed`, hand pitched 25-30 deg down
  above the shoulder; pre-grasp 0.10 m back, line in to bar front + 1.4 cm, close 0.6 s (one finger stalled on the bar
  in 3 of 4 grasps: command 6 mm past the bar centre). `K.rotate_about(hinge, [0, 0, 1], a, T, track=tr, partial=True)`
  (a > 0 when the hinge is on the robot's right). The arm alone reached 40-57 deg on fridges and microwaves, 90 on
  cabinets; finish with the grip kept: `await K.hold()` then `K.orbit_about(hinge_xy, a_rest, 5.0)` (two tasks).
  Never open the gripper and then drive (open fingers stay hooked). Release a door the arm must reach past only
  beyond 70 deg, then leave by straight lines.
- Close a door open toward the robot (four tasks): base on its outer side, free edge >= 0.25 m ahead of the arm base;
  hand tilted 30-35 deg toward the door, closing axis along it; round the free edge with `K.move_path(..., P=P)`;
  start 5 cm off the outer face at about 0.85 of its width; `K.rotate_about(hinge, [0, 0, 1], a, 2.8, keep_hand=True)`
  to 3 deg past closed. High doors: from below, hand up (`K.HAND_UP` seed). A door flat in a 4 cm slot against a wall:
  hook the closed fingers 1.9 cm past its free edge (measured from the torso camera's end strip), then the same sweep.

## Bottom-hinged doors
- Open (three tasks): pinch the bar handle, then rotate about the bottom hinge while gripping. Dishwasher and wall oven
  fired at 30-35 deg; a toaster-oven door needed 71-80 deg (plan >= 90). Level hand for low bars; a hand pitched 30 deg
  down (closing axis in the vertical plane, seed `K.elbow_up_seed`) for bars near or above the arm base. Park so the
  grasp is 0.6-0.68 m ahead; an arm swing started during the drive bulged 9 cm forward mid-path - delay it.
- Close (four tasks): door leaning ~30 deg open: closed fist, hand 45 deg forward-down, from 10-12 cm in front of the
  face at top edge - 8 cm push straight to the closed plane + 2.5 cm. Door far open (66-80 deg, near flat): get under
  it - a level hand under the handle bar, or closed fingers 1.5 cm under the free edge - and swing about the hinge with
  the hand orientation kept (`keep_hand=True`) by the open angle + 6-11 deg, then push 3 cm toward the oven.
  Park with the free edge about 0.36-0.47 m ahead of the arm base (0.39 m hit the j4 limit in one task).

## Drawers and racks
- Close a drawer (two tasks): back up until the push start is >= 0.5 m from the arm base; `K.planar_ik(p, 55-60)` per
  waypoint, j7 rolled so the hand's wide side lies flat; push below the handle from 8 cm before to the face + 2 cm.
- Open a drawer: bar handle - level pinch (closing axis vertical, flipped wrist, torso 0.15), handle about 0.58 m ahead,
  pull about 0.3 m by arm, finish with a slow base drive. Handle-less crisper panel inside a fridge - pinch its rim
  with the hand tilted 27 deg toward the fridge (chosen by `K.clearance` against the shelf above), pull 8 cm by arm,
  check the panel moved, then `K.drive_by(dx=-0.4, vmax=0.25)` holding. Both fired during the pull.
- Rack OUT: horizontal pinch of its front edge, pull to the stall, `K.hold()`, open, `K.retreat()`. A wire rack holding
  food: fingertips on the wires 2 cm behind the front bar, gripper slightly closed, pull toward the robot 4 cm below
  contact (correct=0); a constant hand height means the rack follows.
- Rack IN (two tasks): closed fist on the front lip, yaw along the slide, pitch 40 deg (rolled by pi to clear an upper
  lip) or 80 deg flattening to 46 deg to pass under a top panel; plan every 1 cm waypoint (`K.planar_ik`, steps <= 0.055
  rad); push to the lip's fully-in position. Success fired at the end of the stroke, no release.
- Counter lips overhang drawer and dishwasher faces: reach low handles via a waypoint about 0.2 m back (`K.move_path`).

## Failure modes (episodes ended)
- 1: wrong fixture for the wording (double vs single cabinet). 1: parked too close to a door open against a neighbour.
  1: reaching into a fridge without a clearance check (door bins, closed door's handle).
