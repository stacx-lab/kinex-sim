---
name: kitchen-controls
description: Actuate kitchen controls with the PandaOmron - front-panel knobs (stove, toaster oven - which knob, which way, K.turn_wrist), presses with K.press (buttons, switches, kettle and toaster levers), faucet levers, preconditions, and how to probe an unfamiliar control.
---
# Knobs, buttons, levers, switches

## Facts
- Success fires during the gesture (presses on contact or mid-push, knobs mid-turn) in every control task so far:
  wrap gestures in `try/except K.EpisodeEnded`. No release or retreat was needed.
- Measure controls from a wrist close-up 10-20 cm away: torso cameras were 1-7 cm off on small or thin parts and could
  not tell look-alike knobs apart. `K.face_png(P, C, box)` gives a straight-on picture of a panel.
- The arm is soft: a press stops short of its target, so command past where the part should stop (`K.press(depth=)`).
  A stiff lever moved only after a target 6.8 cm past contact; 2-4 cm stalled. Read the torso height only after
  `K.torso_to` returns.

## Front-panel knobs (stove, toaster oven; worked in three tasks)
- Which knob: stove knobs carry a 2x2 dot diagram (dark dot = its burner, top row = rear burners) - read it per knob,
  layouts differ (two tasks); toaster-oven knobs are told apart by labels and dial numbers.
- Which way: off = bar vertical with the pointer up; the bar is symmetric, so read the pointer end (a knob 14 deg off
  vertical by its bar was really at -166 deg). With the hand pointing into the panel, +j7 turns clockwise as seen
  from the front (two tasks); counter-clockwise by 70-80 deg turned a burner on, clockwise turned a timer on.
- Procedure: back the base until the knob is about 0.5 m ahead (from the start pose they were unreachable). Approach
  along the shaft, fingers across the bar, fingers open; IK with a level hand (flipped-wrist seeds `K.FLIPPED_WRIST_2`
  below arm-base height, `K.level_seed` at appliance height; `planar_ik` cannot do level hands). Line in to the bar
  front + 7 mm, close 0.5 s, then `K.turn_wrist(angle, 1.0)` (choose the hand roll that leaves j7 room; it refuses
  otherwise) or `K.rotate_about(knob, shaft_axis, angle, 1.2)`. Turns of 58-80 deg were enough.

## Presses (`K.press(point, R, depth)`; closed gripper, pre-pose then a straight line)
- Lid button on top of a kettle handle: hand straight down, 5 cm above, press 2 cm below its top, correct=0 (2.2 s).
- Kettle on-switch tab under the handle: fingers pointing at the body, pitched 20 deg down, 2.2 cm in from the tab's
  tip, 3 cm down, hold 0.5 s - with the lid latched flat first (presses with the lid not flat did nothing; which of
  lid state and press depth mattered is not settled).
- Stiff kettle lever under the handle: from the handle side pitched 35 deg down, closing axis across it, 6.8 cm past
  contact (`K.ik` + `K.send_arm` over 0.4 s, then wait).
- Toaster lever: hand pitched 45 deg (a level hand was unreachable that close and high), TCP 3 cm above the knob,
  fingertips 1.7 cm short of the face, push 10 cm down along the face's measured slope, correct=0.
- Microwave START: door closed first, torso 0, hand pitched 10 deg down and rolled -90 deg to clear the handle,
  pre-pose 6 cm, push 1 cm past the button face.
- Faucet side lever: gripper closed, forward-down 40 deg, TCP 3 cm above the lever's stub on the body side, sweep
  the lever top SIDEWAYS AWAY from the faucet body about 10 cm in 1.2 s; push-away, pull and toward-body sweeps did
  nothing (one episode lost). Keep the hand clear of the hanging spray head.

## Probing an unfamiliar control
1. Wrist close-up; find the moving part, its axis and anything it depends on (a lid that must be latched, a door
   that must be closed) and verify that precondition with depth first.
2. Plan each candidate gesture offline (IK for every waypoint), most common first.
3. One gesture per exec, then check the episode state and the part (depth, angle). Press the moving part 2-3 cm
   deep and away from its very tip before concluding it does nothing; after two full-depth failures switch gesture.
   A control pressed only at its edge and shallowly looked dead and cost an episode.
4. Record the gesture that worked (direction relative to the control's body) in the memo.
