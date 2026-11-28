---
name: kitchen-doors-drawers
description: Open and close hinged doors (fridge, microwave, oven, dishwasher, cabinets), push drawers shut and slide racks out with the PandaOmron, using kinex.lib.kitchen push / rotate_about / move_tcp; door-state checks and reach limits.
---
# Doors, drawers, racks

## Facts
- Check the start state; never assume it from the instruction (a microwave door said to be usable started closed).
- Pushing a door or drawer shoves the base: re-read odometry and re-measure after every contact.
- Success fires the moment the fixture reaches its end state (drawer closed, door shut, rack out) - sometimes only at
  the very end of the stroke, or only after the gripper releases the pulled part.
- Reach with a forward/down hand: TCP 0.45-0.88 m ahead of the arm base (torso 0, 45 deg pitch); closer than that the
  elbow hits its limit, so back the base up first (`K.drive_by(dx=-d)`), then move the arm only after the base stopped
  (a base move run concurrently with the arm put the hand into an oven panel).

## Procedures that worked
- Close a drawer (pushed out toward the robot): close the gripper, hand pitched 45 deg down, TCP about 7 cm above the
  drawer floor and below the front's top edge; approach 5 cm back and 14 cm up, drop straight to 5 cm before the
  face, push straight in at about 0.15 m/s to past the closed-face plane (`K.push(start, direction, distance,
  R=K.rot_forward(45, yaw))`). If the closed position is beyond reach, finish with a short base drive forward.
- Close a hinged door that leans open toward the robot (dishwasher): gripper closed, hand vertical, straight lines from
  the current joints: above the door's top edge, down in front of its outer face to mid-height, then a horizontal push
  to the closed-face plane. A pulled-out rack was pushed in by the door itself.
- Close a side-hinged door (microwave): from the OUTER side, TCP down, 4.5-6 cm off the outer face at about 0.4 m from
  the hinge, sweep toward closed (re-station the base in front for the last part); TCP stopping 1-2 cm short of
  the face plane = shut.
- Open a side-hinged door by its handle (fridge, microwave): horizontal approach, fingers closing across the vertical
  handle (flipped-wrist IK family), pre-grasp 0.10 m back, line in until the bar is between the pads, close 0.7-0.8 s,
  then pull along the arc about the hinge: `K.rotate_about(hinge_point, [0, 0, 1], angle, duration)` (facing the
  door: angle > 0 when the hinge is on the robot's right, < 0 when on its left) in
  stages - about 18-36 deg first, re-estimate the hinge from the handle's path (`K.fit_circle` on the TCP xy positions
  recorded during the first stage), continue (2-4 deg steps, ~0.1 s per step).
  Then release, back 8-10 cm along -approach, go round the free edge and push the door from the inside to its stop
  (TCP down, about 6 cm off the inner face, 0.45 m from the hinge).
- Slide a rack out: horizontal pinch of the rack's front edge (approach +x, closing axis vertical, flipped wrist),
  pre-grasp 10 cm in front, line to edge + 1.5 cm, close 0.6 s, pull straight toward the robot until it stalls,
  then `K.hold()`, OPEN the gripper and move the hand away (`K.retreat(up_first=True)` when the door slopes up toward
  the robot) - success fired only after the release.
- Reaching into an opened fridge/cabinet: check the planned postures with `K.clearance(qs, P, torso,
  ignore=target, exclude_q=q_at_capture)` against the opening, the closed door's handle and the open door's bins;
  roll the hand (closing axis vertical) to pass the bins, roll back inside; park the base toward the open-door side.

## Failure modes
- (ended 1 episode) six reaches into a fridge stalled on unseen door bins/handles; the base was shoved 18-25 cm.
- (cost seconds) door-angle estimate from a fitted line was wrong; use an occupancy grid.
- (cost seconds) IK for a horizontal hand at handle/rack height fails in the normal family: seed the flipped wrist
  (j5 near +-2.5, j7 near -0.8) or tilt the hand.
