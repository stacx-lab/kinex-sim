---
name: kitchen-controls
description: Actuate kitchen controls with the PandaOmron - appliance buttons (microwave, coffee machine, blender; they register when the hand backs off), K.press with depth and back-off, front-panel knobs (stove, toaster oven) with K.turn_wrist, faucet levers (on/off/temperature), sink spout swings, kettle and toaster levers, preconditions, and probing an unfamiliar control.
---
# Buttons, knobs, dials, levers, faucets

## When a control registers (verified over many tasks)
- Knobs, dials, levers, faucets, spouts, kettle switches: mid-motion, in contact; knobs need no back-off (tested).
  Appliance buttons (microwave start/stop, coffee machine, blender power): only as the hand backs away - held presses of
  1-1.4 s did nothing in six tasks; success came 0.05-1.1 s into a straight back-off (0.11 m was once too short):
  keep the default `K.press(point, R, depth, back=0.22)`. Wrap gesture and back-off in `try/except K.EpisodeEnded` in one exec.
- Composite tasks (10 tasks): placements first, control last - success fires mid-gesture once all goals hold; a correct
  placement is silent and needs no 0.3 m retreat. Clean control costs: knob 10-16 s (drive, view, grasp, turn), faucet
  push 4-9 s, mixer dial + head ~19 s - keep twice that in hand (two episodes ran out of time on the control).
- Preconditions: blender power needs its lid seated (3 tasks, kitchen-lids); microwave START failed with the door open;
  kettle switch only with its lid flat; a stand-mixer dial turn fired only once the head was closed (2 episodes: dial, then head).

## Find, measure, press
- Torso cameras could not read labels, icons or dot diagrams (5 tasks): wrist close-up + `K.crop_png(..., scale=5-8)`;
  the wrist image turns with the hand roll (flipped wrist: 180 deg, 2 tasks) - map sides with `K.pixel_point`.
- Depth of a control ahead of the hand = median / histogram peaks of its own points, never a low percentile (the axis
  streak pulled fronts 3-7 cm near, 3 tasks); `K.drop_robot` deletes that tube (3 cm, 0.18 m): pass `streak=0` there.
- Raised buttons: points 2-20 mm in front of a `K.fit_plane` panel fit (coffee-machine pictures were flat print; the
  button was a small raised square at a corner). Blender: the small light power-icon button by the dial, never the dial.
- Press depth past the face, correct=0: flush buttons 0.015-0.035 m (a 1.3-2.4 cm stall = contact), kettle lid button
  0.02, kettle switch 0.03, stiff kettle lever 0.07; toaster lever: pitch 45, TCP 3 cm over its knob, 10 cm down the face
  slope. Vertical panels: level or 10-40 deg pitch, closing axis vertical, `direction=` = into the panel. K.press uses a
  plain move_tcp to its pre-pose: reach that first by a checked straight line (3.1-4.4 rad jumps seen in 4 tasks).

## Knobs and dials (stove 8 tasks, toaster oven 2, stand mixer 1)
- Which: 2x2 dot diagram per stove knob (dark dot = its burner, top row = rear), read from one wrist view 0.15-0.2 m out,
  `K.rot_forward(10-15)`, 7 cm above the knob. The knob in front of a burner was another burner's (5 tasks); two numbered
  oven dials share the row; a lit burner's bar is the one not vertical (2 tasks). Toaster oven: read the labels (TIMER was
  upper, TEMPERATURE lower in 2 scenes). Pointer = the white-marked bar end (off = bar vertical, pointer up; on a lit knob it lies on the
  printed arc), best read 7-9 cm out (0.14-0.2 m failed once): the pre-pose doubles as that close-up.
- Park for a level grip: stove knob front 0.48-0.54 m ahead, 8 cm pre-pose (6 tasks; 0.45 straight ahead: j4/j5 at limits;
  0.42 worked 0.27 m aside); seen once, a stand-mixer dial well above the arm base: 0.43-0.45; toaster-oven knobs
  reached from the start pose (2 tasks). Check: `K.reach_options(knob, pitches=(0,), yaw_deg=<bearing into the panel>, rolls=(0, 180), offsets=[...])`.
- Grasp along the shaft, closing axis across the bar (SVD of its front 4-7 mm slab), flipped wrist (seed
  `K.FLIPPED_WRIST_2`, fallback=False). Pick the roll for the turn at the view pose (a later flip cost 3.1-3.3 rad / ~5 s
  twice): for CCW `K.rot_forward(0) @ diag(-1, -1, 1)` gave j7 +0.5..+0.9 (3 tasks), plain `rot_forward(0)` -2.1..-2.5.
  Pre-pose 8 cm out, open, straight in at 0.04-0.1 m/s to bar front + 3..5 mm (7 tasks; -1.6 mm closed on air).
- Turn: `K.turn_wrist(angle, 1.3-2.5, correct=0)`, + = clockwise seen from the front; it raises unmoved at a j7 limit.
  - Stove ON = CCW, -1.2..-1.45 rad, fired mid-turn (6 tasks); CW from off is blocked (bar stayed, j7 lag 0.8; 2 tasks).
    Heat levels lie CCW from off and fire on entering the band (low within -0.9 rad over 2.5 s, medium within -1.4;
    1 task each): turn slowly, knob last. Seen once: "lower heat" fired only ~1 rad toward off (0.9 did not).
  - OFF = CW to pointer-up by the measured pointer angle + 3-5 deg (143-169 deg turns; 2 tasks), not a fixed 60-80 deg.
  - Toaster-oven timer / temperature up = CW +1.15-1.4 rad (2 tasks). Seen once: mixer dial CW +1.55 rad, then close the head.
- No end after a turn: zoom or re-fit the bar first. Unmoved + j7 lag ~0.8 rad = blocked way (other roll, other way);
  unmoved + tiny lag = missed the bar (3-5 mm deeper); 2 tasks each. Never probe away from the asked heat change.

## Faucets (side lever: thin rod on a hub beside the column; 9 tasks)
- Rod top swept sideways AWAY from the column = ON, back toward it = OFF (9 tasks); pulls toward the robot, pushes to the
  wall, presses down left the flow alone (4 tasks). Fore/aft = temperature: seen once: wall = cold, robot = hot, ~45 deg.
- Approach yaw 0-40 deg TOWARD THE COLUMN for either sweep (hand from the lever's outer side; 8 tasks), pitch 0-40, closed
  fingers, thin side along the sweep. Yawing toward an ON sweep hit the gooseneck in every plan, and a lever far to the
  side ran the arm through the spray head: park with the rod ahead or a few cm to the column side of the arm axis.
- Contact: TCP at the rod front face + 0.5-1.3 cm (at the face the fingers passed in front), start 2-3 cm on the
  sweep-start side, 1-3 cm below the rod top (6 tasks; 3 cm higher passed over). Sweep one straight line commanded
  10-13 cm at 0.03-0.06 m/s, correct=0, max_err=None; the hand makes 4-6 cm (ON fired at ~4.6 cm, 2 tasks). A stall
  after 2-3 cm is resistance, not the stop: repeat the same way deeper and longer (switching axes lost one episode and
  13-50 s in four tasks). Verify: blue points under the spout in torso clouds (hue 170-260, sat >= 0.15; ~100-200 on,
  0 off; 4 tasks); for clearance cut a 2.5 cm cylinder around the stream, keep the spout head.
- Seen once (every push plan hit a gooseneck): torso 0.2, hand down straddling the stick 3 cm below its top, closing
  along the hub axis, `K.rotate_about(hub top, hub axis, radians(80), 2.0, keep_hand=True, correct=0)` = ON, -90 deg = OFF.
- Spout swing: pinch the pipe from above, `K.rotate_about` the column axis (pivot = column front face + half its width,
  checked by a constant tracked radius); "right" = tip to the robot's right; plan the arc first (`K.plan_arc`).

## Probing an unfamiliar control
- Wrist close-up: moving part, axis, precondition (lid seated, door closed, head down) - verify it first. Plan gestures
  offline (`K.plan_arc`, `K.move_path(..., plan_only=True)`), most common first; one per exec, back off 0.2 m, wait 0.5 s,
  judge. Partial motion = more travel the same way; switch gesture only after two full-depth failures; write the memo.
