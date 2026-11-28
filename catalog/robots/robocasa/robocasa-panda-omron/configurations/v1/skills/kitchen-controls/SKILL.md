---
name: kitchen-controls
description: Actuate kitchen controls with the PandaOmron - buttons (microwave start), faucet levers, knobs and switches - what worked, the order constraints, and how to probe an unfamiliar control without wasting the sim budget.
---
# Buttons, levers, knobs

## Facts
- A control acts on contact or motion and the episode ends the instant every goal condition holds, so the last
  control often ends the episode by itself: do it last, after placements and door closing.
- Torso cameras can be several cm off on thin parts (a faucet lever rod was 7 cm off once); measure controls with the
  wrist camera from 10-20 cm away.
- Read the torso height only after a torso move has finished (`K.torso_to` waits); a reading taken mid-move made two
  presses land 17 cm low.

## Procedures that worked
- Push button (microwave START, door CLOSED first; a press with the door open did nothing): torso 0, base about 0.5 m
  behind the button, TCP pitched 10 deg down, hand rolled -90 deg about the approach (closing axis vertical) so the
  fingers clear the door handle beside the keypad; pre-pose 6 cm in front, then a short straight push to about 1 cm
  past the button face (`K.push(button - 0.06*d, d, 0.07, R=...)`). Success came on contact.
- Faucet side lever (thin rod on a stub at the side of the faucet body): gripper closed, approach forward-down 40 deg,
  closing axis tipped 45 deg; TCP about 3 cm above the stub on the body side of the rod; sweep the rod top SIDEWAYS
  AWAY from the faucet body, about 10 cm over 1.2 s. Water came on about 2 s in. Pushing the lever away, pulling it
  toward the robot, or sweeping it toward the body did nothing (45 s lost in one episode). Route the hand around the
  hanging spray head (it was hit twice).

## Probing an unfamiliar control (knob, toggle, lever of unknown type)
1. Measure it from a wrist close-up; identify its moving part and the likely axis (knob: rotation about its shaft;
   lever: rotation about its pivot; button: translation into the face).
2. Plan each candidate gesture offline (IK for every waypoint); order them by how common they are for that control.
3. Try one gesture per exec, short (1-2 s), then `wait` a moment and check whether the episode ended or the scene
   changed (water, light, display, part angle in the cloud). Two failed tries of one gesture: switch gestures.
4. Knobs: grasp the knob rim with the closing axis across it and rotate the TCP about the knob axis with
   `K.rotate_about(knob_center, knob_axis, angle, duration)`; or push the knob's edge tangentially.
5. Record the gesture that worked (direction relative to the control's body) in the memo's `## For the library`.
