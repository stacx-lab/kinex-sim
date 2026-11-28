---
name: kitchen-doors-drawers
description: Open and close side-hinged doors (cabinet, fridge, microwave), bottom-hinged doors (dishwasher, oven), drawers and racks with the PandaOmron - parking, hinge and door-angle measurement, handle grasps, arcs with K.rotate_about, finishing a door with K.orbit_about, outer-face sweeps.
---
# Doors, drawers, racks

## Facts (verified over several tasks)
- Success fires on the fixture's state alone, during the motion: openings while still gripping the handle (cabinet,
  fridge, microwave, dishwasher, drawer), closings during the sweep or push stroke. No release is needed, except
  for a pulled rack (it fired only after the gripper opened). Wrap gestures in `try/except K.EpisodeEnded`.
- Measure the start state; never assume it from the instruction. Read the wording literally: "the cabinet doors" =
  every door of one double cabinet; "the cabinet door" = a single-door cabinet - opening both doors of the double
  in front gave no success (one episode lost).
- Park before any arm motion (base and arm in separate steps): the target 0.5-0.6 m ahead of the arm base; for a
  door open toward the robot, its free edge at least 0.25 m ahead and the base on the side the hand pushes from.
  Parked too close, every arc stalled until the time ran out (one episode lost).
- Hinge: on the face plane 1-1.5 cm inside the hinge-side seam (cabinets); about 6 cm behind the face and 9 cm in
  from the side edge (one fridge model). A circle fit of a short (<= 25 deg) handle path was off 4-20 cm in 3 of 5 fits:
  accept it only when its radius matches the hinge-handle distance.
- Door angle: fit the face line with banded inliers (3 cm band, then 8 mm) from a camera that sees the face
  broadside (the opposite torso camera; the wrist camera looking up for doors above the shoulder): about 1 deg.
  `K.door_angle(P, hinge)` scores candidate angles; check either in `K.topdown_png`.

## Open a side-hinged door by its vertical bar handle (worked in four tasks)
1. Park with the handle about 0.2 m beside the arm base on the side AWAY from the hinge (with the handle on the
   hinge side the arc stopped at 66 deg); torso 0.3-0.34 for handles above the shoulder.
2. Grasp: approach into the door, fingers closing horizontally across the bar, `K.elbow_up_seed` (not the flipped
   wrist: it gave 8-52 deg arcs here); above the shoulder pitch the hand 25-30 deg down and free the pitch
   (`free_axis=[0, 1, 0]`). Pre-grasp 0.10 m back, line in to bar front + 1.4 cm, close 0.6 s. One finger stalled
   on the bar in 3 of 4 grasps: command the TCP 6 mm past the bar centre toward it with the fingers closed.
3. Pull: `K.rotate_about(hinge, [0, 0, 1], a, T, track=tr, partial=True)` (facing the door: a > 0 when the hinge is
   on the robot's right). Cabinet doors: about 25 deg in 1.6 s, re-check the hinge, the rest to the 90 deg stop in
   2.6 s. Fridge and microwave doors: the arm alone reached 40-57 deg; the rest was done with the base while keeping
   the grip - `await K.hold()` then `K.orbit_about(hinge_xy, a_rest, 5.0)` circles the hinge (microwave, success 3 s
   in); a base strafe with the arm re-solving IK every 0.1 s at 8 deg/s did it for a fridge (success at about 83 deg).
   Do not plan an inside push after the pull: every path checked ran the arm through the door.
4. Never open the gripper and then drive: open fingers stayed hooked on the bar and dragged the door. Between doors:
   open, back 6 cm along -approach, drive straight back 0.35 m, then tuck the arm.

## Close a side-hinged door that stands open toward the robot (worked in three tasks)
- Base on the door's outer side, free edge >= 0.25 m ahead of the arm base. Reaching round the free edge from the
  inner side pushed the door further open, jammed the forearm and shoved the base 11 cm.
- Hand tilted 30-35 deg from vertical toward the door, closing axis along the door (a vertical hand hit the handle);
  go round the free edge with straight segments `K.move_path([...], P=P)` (a joint move clipped an edge once);
  start 5 cm off the outer face at about 0.85 of the door width from the hinge.
- Sweep: `K.rotate_about(hinge, [0, 0, 1], a, 2.8, keep_hand=True)` to about 3 deg past closed (a hand turning with
  the arc flipped the wrist at 7 deg and failed at 32 deg). A brisk sweep let a fridge door coast shut by itself.
- Door bottom above the shoulder: reach from below with the hand pointing up (seed `K.HAND_UP`, tilted 15 deg away
  from the door), sweep by the opening angle + about 7 deg; stopping 1-2 cm short of the face plane = shut.

## Bottom-hinged doors (dishwasher; untested on oven and toaster-oven doors - measure the same way)
- Close (two tasks): measure the door by fitting x = a + b*z over 5 cm z-slices; closed gripper, hand 45 deg
  forward-down, start 10-12 cm in front of the face at top edge - 8 cm, push straight to the closed plane + 2.5 cm
  at about 0.2 m/s in one stroke. If j7 lands near its limit, use the hand rolled by pi (`R @ diag(-1, -1, 1)`).
- Open (one task): back the base about 0.3 m (the sweep clears the counter lip), pinch the bar handle with a level
  hand (closing axis vertical, elbow-up seed), pull along the hinge arc in 2 deg IK steps; the IK limit was about
  32 deg and success fired at the end of it.

## Drawers and racks
- Close (two tasks): back up until the push start is >= 0.5 m from the arm base; plan every waypoint with
  `K.planar_ik(p, 55-60)` (45 deg hit the j6 limit near arm-base height) and roll j7 so the hand's wide side lies
  flat to the front; push below the handle from 8 cm in front to the cabinet face + 2 cm. Success fired mid-push.
- Open (one task): level pinch of the bar (closing axis vertical, flipped wrist, torso 0.15) with the handle about
  0.58 m ahead and 0.15 m toward its side; pull straight back about 0.3 m by arm, finish with a slow base drive.
  Counter lips overhang drawer and dishwasher faces: reach low handles via a waypoint about 0.2 m back (`K.move_path`).
- Slide a rack out: horizontal pinch of its front edge, pull until it stalls, `K.hold()`, open, `K.retreat()`.
- Reaching into an opened fridge or cabinet: `K.clearance(qs, P, torso, ignore=target, exclude_q=q)` against the
  opening, the closed door's handle and the open door's bins; roll the hand (closing axis vertical) past the bins.

## Failure modes (episodes ended)
- 1: parked too close to a door open against a neighbour; pulls and pushes from beside it stalled - back up first.
- 1: opened the double cabinet when the instruction said "door".
- 1: six reaches into a fridge stalled on unseen door bins and handles (no clearance check).
