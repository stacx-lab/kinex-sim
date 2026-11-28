---
name: kitchen-controls
description: Actuate kitchen controls with the PandaOmron - appliance buttons (microwave, coffee machine, blender; they register when the hand backs off), K.press with depth and back-off, front-panel knobs (stove, toaster oven) with K.turn_wrist, faucet levers (on/off/temperature), sink spout swings, kettle and toaster levers, preconditions, and probing an unfamiliar control.
---
# Buttons, knobs, levers, faucets

## When a control registers (verified over many tasks)
- Appliance buttons (microwave start and stop, coffee machine, blender power) registered only as the hand backed
  away: pressing and holding 1-1.4 s did nothing in six tasks; success came 0.05-1.1 s into a straight back-off of
  0.03-0.2 m (0.11 m was not enough once). `K.press(point, R, depth, back=0.22)` presses and backs off.
- Levers, knobs, faucets, spouts and kettle buttons registered during the motion (mid-push or mid-turn).
- Wrap every gesture and the back-off in `try/except K.EpisodeEnded` in the same exec.
- Preconditions: a blender's power button did nothing until its lid was seated (three tasks; check with
  `K.surface_tilt`, kitchen-lids); a microwave START press with the door open did nothing; a kettle switch worked
  only once its lid lay flat.

## Find the right control
- Measure small controls from a wrist close-up 8-15 cm away; `await K.crop_png(cam, u0, v0, u1, v1)` zooms in (the
  wrist image may be rotated 90-180 deg). Torso cameras were 1-7 cm off and could not read labels or icons.
- The real button can be a small raised part: fit a plane to the panel (`K.fit_plane`) and keep points 2-20 mm in front
  of it (a coffee machine's pictures were flat print; its button was a 1.4 cm square at the panel's corner).
- Blender: the power button is the small light button or dot beside the big speed dial; a dial press did nothing.
- Stove knobs: each carries a 2x2 dot diagram (dark dot = its burner, top row = rear burners); layouts differ.
  Toaster-oven knobs are told apart by labels and dial numbers.

## Presses (`K.press`; fingertips sit about 1.3 cm beyond the TCP)
- Depth past the face with correct=0: flush buttons 0.015-0.035 m (the hand stalls 1.3-2.4 cm short = contact),
  kettle lid button 0.02 m, kettle switch 0.03 m, a stiff kettle lever 0.07 m past contact.
- Vertical panels: level or 10-40 deg pitched hand, closing axis vertical; `direction=` along the panel normal when
  the hand is pitched; yaw 15 deg off the handle beside a microwave keypad; hand rolled -90 deg to clear a handle.
- Toaster lever: hand pitched 45 deg (a level hand was unreachable that close and high), TCP 3 cm above the knob,
  push 10 cm down along the face's measured slope, correct=0.

## Knobs (worked in five tasks)
- Back the base until the knob is about 0.5 m ahead. Approach along the shaft, fingers open, closing axis across the
  bar; IK seeds `K.FLIPPED_WRIST_2` below arm-base height, `K.level_seed` at appliance height.
- Grip only the bar: line in to the bar front - 4 mm .. + 7 mm; a grip on the knob body stalled at 20 deg.
- Turn with `K.turn_wrist(angle, 1.0)` (pick the hand roll that leaves j7 room; +j7 = clockwise seen from the front)
  or `K.rotate_about(knob, shaft_axis, angle, 1.2)`. Off = bar vertical with the pointer up; the bar is symmetric,
  read the pointer end. 58-80 deg turns were enough; success fired mid-turn.

## Faucets (four tasks)
- Side lever: sideways tilt sets flow - top swept AWAY from the faucet column = on, back toward the column until upright
  = off; fore/aft tilt sets temperature (toward the robot = hot, toward the wall = cold, push about 45 deg). Read the
  tilt from 1 cm height slices of the lever's points.
- Gesture: closed fingers, approach yawed 20-35 deg toward the sweep and pitched 20-40 deg down, the hand's thin side
  along the sweep (it is 0.2 m wide along the closing axis); plan with IK + `K.clearance` against the column and the
  spray head. The lever is slow: command about twice the travel (the hand lags 5-6 cm).
- Spout swing: pinch the spout pipe from above and `K.rotate_about` the column's vertical axis (pivot = column front
  face + half its width, checked by a constant tracked radius); "right" = tip to the robot's right (+ about +z).
  Plan the whole arc first (`K.plan_arc`): torso 0.15 had margin where torso 0 ran out of reach.

## Probing an unfamiliar control
1. Wrist close-up; find the moving part, its axis and any precondition (lid seated, door closed) and verify it first.
2. Plan candidate gestures offline (`K.plan_arc`, `K.move_path(..., plan_only=True)`), most common first.
3. One gesture per exec, then back the hand off 0.2 m and wait 0.5 s before judging. Press 2-3 cm deep and away from
   the part's tip; after two full-depth failures switch gesture. Record what worked in the memo.
