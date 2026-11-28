---
name: dojo-pushing
description: Non-prehensile manipulation on the RoboDojo station - pushing objects or tools with closed grippers (dojo.push, plan_line), squaring a row against a straight edge, moving a box or container by pinching its wall, sweeping; tipping and over-push risks and how to verify.
---
# Pushing, sweeping, dragging

## Facts
- Closed fingers pointing down make a flat pusher face across the finger-closing axis (`dojo.push` puts
  the closing axis perpendicular to the stroke). Joint tracking is stiff: a pusher moves objects
  rather than yielding; a blocked pusher shows as joint lag (`execute` ok False).
- Heights: pointing down, the fingertips reach ~3 mm below the TCP; a TCP 1–1.5 cm above the table
  pushes anything taller than ~1.2 cm without scraping the table. Measure the table height first
  (dojo-perception).
- Pushed tall objects tip: a ~9 cm doll pushed ~0.9 m in long strokes fell over and ended the episode.
  An over-long push slid a laptop off its riser. Tall or top-heavy objects: grasp them instead (re-check
  whether they fit the gripper with a wrist-view width — head widths near the image edges are inflated).
- Pinching a box's wall and moving the gripper moves the box rigidly (5 of 5 tries): rotate it about the
  pinch point, or pull it toward the robot.

## Procedure: push to a line or a target
1. Measure object(s) and the target line (head camera, top-face plane). Plan strokes ≤10 cm.
2. `await dojo.push(side, start_xy, end_xy, z)`: closes the gripper, goes above start, descends
   straight, strokes, lifts (≈3 s per 10 cm stroke at speed 0.6 including descent and lift; the
   recorded strokes were planned faster, 9 cm in 0.6 s). start/end are TCP positions: the contact
   face is ahead of the TCP by about half a finger width (0.5–1.5 cm), so start the TCP 2–3 cm behind
   the near face and stop it ~1 cm short of the target, then re-measure and correct. z = table +
   1–1.5 cm for low objects, below the centre of mass for taller ones.
3. After each stroke take a head image, re-measure positions and yaw, and correct with a short stroke.
4. Keep the gripper closed until clear of the objects; open only after lifting (an opening finger can
   sweep them).

## Procedure: square several objects against a straight tool (worked: three cubes and a set square)
- Use both arms as two pushers behind the tool, a few cm inside each end (objects between them).
- First advance the rear pusher to turn the tool parallel to the row (expect a partial turn), then
  advance both together in straight lines until the tool's front edge passes the farthest object's near
  face by ~1 cm; inspect a zoomed head crop; push 1–1.5 cm more if any object is still rotated.
- The objects end flush against the tool: squared and in one row. ~4.5 s of sim for the whole task.

## Procedure: align a box or container
- Pinch its front wall top-down (a thin wall reads 0.21–0.29), then move the
  TCP along an arc about the box centre (`dojo.plan_tcp_path` with a rotating yaw) or pull straight.
- Keep arm links away from flaps and walls during later transits (`dojo.lowest`): an elbow sweeping
  through the box tipped it over.

## Procedure: close a hinged lid (worked 2 of 2)
- Measure the hinge line and the lid's top edge (head + wrist triangulation of two corners).
- Approach from behind the raised lid with the closed gripper pointing away from the robot, 30° below
  horizontal; then sweep the contact point along the lid's arc (about the hinge, at the lid's length)
  from just past its current angle down to ~8° in ~2 s with `dojo.plan_tcp_path`; contact point a few
  mm in front of the lid surface. The sweep also nudged the whole base ~13°: re-measure afterwards.
