---
name: dojo-pushing
description: Non-prehensile and contact manipulation on the RoboDojo station - pushing or sliding objects to a pose (dojo.push, grasp-and-slide), squaring a row against a straight tool, aligning a box by pinching its wall, closing a hinged lid, pressing buttons that count presses (dojo.press); tipping, lost-object and double-count risks.
---
# Pushing, sliding, pressing

## Facts
- Closed fingers pointing down make a flat pusher face across the finger-closing axis (`D.push` puts
  the closing axis perpendicular to the stroke). The contact face leads the TCP by ~1.1 cm with the
  gripper closed and 1.7–2.0 cm open. A blocked pusher shows as joint lag (`execute` ok False).
- Pointing down, the fingertips reach ~3 mm below the TCP: a TCP 1–1.5 cm above the table pushes
  anything taller than ~1.2 cm without scraping. Measure the table height first (dojo-perception).
- Pushes are imprecise and lose things: long gripper strokes delivered 5 of 16 cubes into a dustpan;
  a tall doll pushed far tipped over; an over-long push slid a laptop off its riser. Picking the same
  cubes and dropping them in worked 4/4. Prefer pick-and-place whenever the rules allow lifting.
- When lifting is forbidden, grasp-and-slide is precise: grip the object and move the TCP at constant
  height while turning (a T-block slid 33 cm and turned 120° in 2.8 s, ending 0.7 mm / 0.02° off).
- Pinching a box's wall and moving the gripper moves the box rigidly (9 of 9 tries).

## Procedure: push to a line or pose
1. Measure the object and the target (head camera, top-face plane). Plan strokes ≤10 cm, one axis at
   a time, re-measuring after each and nudging to within a few mm.
2. `await D.push(side, start_xy, end_xy, z)` (≈3 s per 10 cm stroke at speed 0.6 including descent
   and lift). start/end are TCP positions: start 2–3 cm behind the near face, stop ~1 cm short (the
   face leads the TCP), then re-measure and correct.
3. Keep the gripper closed until clear of the objects; open only after lifting.

## Procedure: square several objects against a straight tool (worked once)
- Two closed grippers as pushers behind the tool, a few cm inside each end; advance the rear one to
  turn the tool parallel to the row, then both together until the tool's front edge passes the
  farthest object's near face by ~1 cm; check a zoomed head crop; push 1–1.5 cm more if needed.

## Procedure: align a box or container
- Pinch a flap-less wall top-down (a thin wall reads 0.21–0.23), then move the TCP along an arc about
  the box centre (`D.plan_tcp_path` with a turning yaw) or pull straight. A tilted closing axis read
  0.62 and spun the box. Keep links, flaps and the gripper housing away from the box afterwards.

## Procedure: close a hinged lid (worked 5/5)
- Measure the hinge line and the lid's top edge (head + wrist triangulation of two corners). Approach
  from behind the raised lid with the closed gripper pointing away from the robot 30° below horizontal,
  then sweep the contact point along the lid's arc (about the hinge, at the lid's length) down to ~8°
  in ~2 s with `D.plan_tcp_path`. The sweep can nudge the base: re-measure afterwards.

## Procedure: press a button (`D.press`)
- `await D.press(side, button_top_xyz)`: closed gripper, hover 2.5 cm above, quickly to 1 cm above the
  given top, then a constant 0.04 m/s descent, stop one step after the stall, rise back to the hover. The
  top estimate must not be more than 1 cm too low (the quick part would hit the cap): err high. Stall-then-lift presses counted 3/3 and
  constant 0.03–0.05 m/s presses counted exactly once; a fast entry counted twice and a height probe
  counted as a press. Every touch is a press: never probe; keep the same profile for every button;
  retreat ≥2 cm above the cap between presses; count your presses in the program, not by looking.
- Locate buttons on the head image (colour blobs on the button-top plane); the cap top is about where
  the stall happens (`press()["z_stall"]`).
