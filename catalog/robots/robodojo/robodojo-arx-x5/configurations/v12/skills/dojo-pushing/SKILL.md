---
name: dojo-pushing
description: Load before pushing, sliding, closing a lid or pressing buttons. Non-prehensile and contact manipulation on the RoboDojo station - pushing or sliding objects to a pose (dojo.push, grasp-and-slide), squaring a row against a straight tool, aligning a box by pinching its wall, closing a hinged lid, pressing buttons that count presses (dojo.press); tipping, lost-object and double-count risks.
---
# Pushing, sliding, pressing

## Facts
- Closed fingers pointing down make a flat pusher face across the finger-closing axis (`D.push` puts
  the closing axis perpendicular to the stroke): both fingers form the face (~9 cm wide open, narrower
  closed), wider than a ~5 cm gap between neighbours; with the closing axis ALONG the stroke one finger
  leads and the narrow side pushes
  (tipped only the target 2/2; the wide face tipped a neighbour). The contact face leads the TCP by
  ~1.1 cm closed and 1.7–2.0 cm open. Close the gripper first (a push sent with open fingers shoved a
  whole row). A blocked pusher shows as joint lag (`execute` ok False).
- Pointing down, the fingertips reach ~3 mm below the TCP: a TCP 1–1.5 cm above the table pushes
  anything taller than ~1.2 cm without scraping. Measure the table height first (dojo-perception).
- Pushes are imprecise and lose things (13 episodes ended by pushes): long gripper strokes delivered 5
  of 16 cubes into a dustpan;
  a tall doll pushed far tipped over; an over-long push slid a laptop off its riser. Picking the same
  cubes and dropping them in worked 4/4. Prefer pick-and-place whenever the rules allow lifting.
- When lifting is forbidden, grasp-and-slide is precise: grip the object and move the TCP at constant
  height while turning (a T-block slid 33 cm and turned 120° in 2.8 s, ending 0.7 mm / 0.02° off).
- Pinching a box's wall and moving the gripper moves the box rigidly (every try, 13/13).
- A free flat object poked at one point of its edge turns about the contact (a laptop poked 12 cm
  turned 25° and moved 2 cm; a second push slid it off its riser). Pushed along its edge with the open
  gripper's flat face held horizontal at its base height, through its centre line, one moved 2.4 cm with
  3° of turn (1 test). Closed or open fingers pressing on its top and dragging it (friction drag) kept it
  on its support 3 of 5 times but turned it 9–40° per stroke; the part follows more of the stroke the
  deeper the press (one task: 2 mm → 17 %, 11–12 mm → 70–100 %); never stroke farther than the
  displacement still needed (one 9 cm stroke pulled it off its support). Re-measure the yaw after every
  stroke. The same holds for edge pushes: one stroke ≤ 8 cm moved a flat part as planned (2/2); a 16 cm
  single stroke threw it off its support — split long pushes with an image between strokes.
- Levers and tabs that travel without a hard stop: tilt the closed gripper ~25° away from the face and
  `plan_line` down at ~0.06 m/s to the travel's end (a toaster lever 1/1); `D.press` expects a stall
  and reports "not reached" there.

## Procedure: push to a line or pose
1. Measure the object and the target (head camera, top-face plane). Plan strokes ≤10 cm, one axis at
   a time, re-measuring after each and nudging to within a few mm.
2. `await D.push(side, start_xy, end_xy, z)` (near neighbours pass `yaw=math.atan2(dy, dx)` of the
   stroke so the narrow side pushes; ≈3 s per 10 cm stroke at speed 0.6 including descent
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

## Procedure: close a hinged lid (worked 9/9, two tasks)
- Measure the hinge line and the lid's top edge (head + wrist triangulation of two corners). Approach
  from the side the lid must move away from, closed gripper pointing across the hinge line in the
  closing direction, 30° below horizontal,
  then sweep the contact point along the lid's arc (about the hinge, at the lid's length) down to ~8°
  in ~2 s with `D.plan_tcp_path`. The sweep can nudge the base: re-measure afterwards. A sweep that
  ends at ~8° may leave a seam: image the front edge and press the lid's free strip down if one shows.

## Procedure: press a button (`D.press`)
- `await D.press(side, p)` with p the expected bottom-out height (or a top estimate that errs high):
  closed gripper, hover 22 mm above p, one constant 0.03 m/s descent to at most 2 cm below p, stop one
  step after the stall (or report a stall where the arm stopped short), rise back in 0.2 s. This
  profile counted 13 of 13 presses exactly once; a fast entry counted twice
  and a height probe counted as a press. The first press is the measurement: its `z_stall` serves as p
  for every later press (all within 0.2 mm). Never probe; same profile for every button; count presses
  in the program; pace the dwell from the remaining budget.

## Procedure: strike with a held tool (mallet, stick)
- Contact through a held tool shows no joint lag: check each strike by the tool's measured position
  (one camera ray ∩ the sphere of the tool point's distance about the TCP, or two-view triangulation).
- The tool pivots up in the grip at each contact (2–9 mm): re-measure after every strike and set the
  next strike's depth from it; hover ≥4 cm above the strike point; key/target heights differ by mm, so
  measure each. A failed ordered sequence could be restarted from the first item.
