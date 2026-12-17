---
name: kitchen-controls
description: Actuate kitchen controls with the PandaOmron - appliance buttons and keypads (microwave START, coffee machine, blender; K.press with depth and back-off), front-panel and top-mounted knobs (stove, wall oven, toaster oven, stand-mixer dial) with K.turn_wrist, faucet levers (on/off/temperature), sink spout swings, kettle and toaster levers, scales, preconditions, task order, and probing an unfamiliar control.
---
# Buttons, knobs, dials, levers, faucets

## When a control registers; task order
- Knobs, dials, levers, faucets, spouts, kettle switches: mid-motion, in contact, no back-off. Seen once (top knob):
  no end mid-turn, it fired as the opened hand lifted off - open and lift 0.12 m before re-turning.
- Buttons fire at the end of the stroke or on the back-off (3 tasks each), never in a hold; 1-1.4 s presses did
  nothing (6 tasks): `K.press(point, R, depth, back=0.22)` inside `try/except EpisodeEnded`, one exec.
- Plan EVERY control's view, grasp and turn at the 0 s survey (IK + `K.clearance`, side panels kept). Stateful knobs
  (toaster-oven timer/temperature, mixer dial) reachable from the start pose: set them FIRST unless it is the end trigger
  (state persisted); left last, unplanned, cramped: 6/6 grasps failed in 42 s, lost (2 episodes; planned-last fired once).
- No order given, end-trigger gestures (stove knob, toaster lever, START; 15 tasks): placements first, gesture last -
  success fires mid-gesture once all goals hold. Ordered/timed ("turn off, wait N timesteps, then move"; 3 tasks): follow
  the order, survey or fetch during the wait (N/20 s). Knob 10-18 s, faucet 4-9 s, mixer ~19 s: keep twice that.
- Preconditions: microwave item inside AND door shut (face depth flat across it, 2 tasks); blender lid seated (6 more
  open-jar presses failed); kettle switch: lid flat; mixer: dial state persists with the head open, the end fires once
  the head is FULLY closed (3 episodes; rested 6-9 deg open in 2: check the head-top slope, push its free end, 0.03 m/s).

## Find, measure, press
- Torso cameras could not read labels, icons, keys or dot diagrams (7 tasks; guessed keys failed): wrist close-up
  0.08-0.16 m out + `K.crop_png(..., scale=5-12)`, image turned with the hand roll (90/180 deg), sides by `K.pixel_point`.
- Microwave START = the diamond-icon key (5 tasks), its place varies: read the label in a wrist close-up, save its 3D
  point BEFORE arm or door work blocks the view (guessed panel areas stalled 3-4 cm short, 3 presses). Started with
  <= 15 s left it failed 3/3: finish the door with >= 15-20 s left, back the base off, key ~0.55-0.6 m ahead, a fresh
  level pre-pose (closed fist), `K.press(depth=0.012, pre=0.08)` (seen once: fired first stroke; door-posture presses stalled).
- Depth of a control = median / histogram peaks of its own points, never a low percentile (finger streak pulled fronts
  3-7 cm near); hand right over it: `K.drop_robot(..., streak=0)`. Raised buttons: 2-20 mm in front of a `K.fit_plane`
  panel fit. Blender: the small power-icon button by the dial (a pill play/pause under it on another model), never the dial.
- Depth past the face, correct=0: buttons 0.012-0.035 m (shallow end from a fresh level pre-pose; 1.3-5 cm stall =
  contact, ok:false expected), kettle lid button 0.02, switch 0.03, stiff lever 0.07. `K.press` raises IKFailed, unmoved,
  on a pre-pose joint move > `max_jump` (default 2.5 rad, None = off): presses after 2.5-4.9 rad sweeps all stalled 3-15
  cm short (4 tasks; largest sweep before a firing one: 2.2 rad). Refused: `K.arm_to` a checked `K.ik` pre-pose 5-10 cm
  out (or `K.reset()`), press.
- Toaster lever (3 tasks): black handle atop the slot pair's front-face track (protrusion map, min x per 1 cm cell); closed
  hand, pitch 45-60 by `K.reach_options` (margin, small `K.line_qs` jump), checked move 3-5 cm over it, `K.press(direction=
  (0, 0, -1), depth 0.09-0.10, duration 1.5, correct=0)`; ~2 cm short = down. Seen once: popped by itself 23-29 s later.
- Scales (2 tasks): nothing to press; aim the ITEM centre (wrist view) at the pad centre - 4-5 cm off never counted once.
  Open: rests <= 9 s with the hand <= 8 cm away never registered (4 episodes): rest >= 15 s, hand >= 0.3 m (no lift), report.

## Knobs and dials (front-panel stove 15 tasks, wall oven 1, toaster oven 5, stand mixer 2)
- Which: 2x2 dot diagram per stove knob (dark dot = its burner, top row = rear), level wrist view (rot_forward 0-15)
  0.10-0.2 m out; the knob in front of a burner was another burner's or the oven TIMER (11 tasks). Lit = flame + pointer
  end (white mark; off = up), 7-9 cm out. Which knob is TIMER or TEMPERATURE (toaster/wall oven) varies: read the label.
- Park: knob front 0.47-0.54 m ahead (stove 13 tasks, toaster oven once; <= 0.45: j4/j5 at limits); mixer dial 0.43-0.47,
  torso 0.3, strafed to the head side (2 tasks); toaster-oven knobs from the start pose if in range (4 tasks). Seeds from
  `K.reach_options(knob, pitches=(0,), yaw_deg=<into panel>, rolls=(0, 180))` beat hand-flipped ones (margin 0.2 vs 0.02).
- Grasp along the shaft, closing across the bar (SVD of its front 4-7 mm slab, `K.rot_axes`); pre-pose 8 cm out, open,
  in at 0.04-0.1 m/s to bar front + 3..5 mm, close 0.5-0.6 s; `K.clearance` the open hand (seen once: palm into a cabinet
  end panel beside a bottom knob, 5 retries stalled). Roll at planning (late rolls cost 2.4-5 s, 3 tasks): `K.axis_rot(
  approach, -bar_angle) @ base`, j7 + turn in +-2.8; CCW base `K.rot_forward(0) @ diag(-1,-1,1)`: j7 +0.5..1.5 (8 tasks).
- Turn: `K.turn_wrist(angle, 1.3-3.0, correct=0)`, + = clockwise seen from the front; raises unmoved at a j7 limit.
  - Stove ON = CCW -1.2..-1.45 rad, fired mid-turn (13 tasks; once after 0.42 rad measured); CW from off is blocked.
    Heat levels lie CCW from off, fire on entering the band: turn while reading the dial in a wrist close-up.
  - OFF = CW by the pointer's CCW angle from up in [0, 360) + 3-5 deg (77-206 deg, 4 tasks); never the shorter way.
  - Oven / toaster-oven temperature or timer up = CW, fired at +0.87..+1.4 rad (5 tasks; +1.5 moved a timer ~63 deg, ok);
    max/lowest settings: turn while reading the dial in a wrist close-up. Mixer dial CW +1.55 or 2 x +0.8 (2 episodes).
- Top-mounted cooktop knobs (2 tasks): label map via `K.view_from_above(label, 0.10-0.15)` + crop scale 8-12; hand down
  `K.rot_down(close_yaw across the bar)`, TCP knob top - 3..4 mm, close 0.6 s, `K.turn_wrist(-1.3)` = CCW from above = ON.
- No end after a turn: zoom or re-fit the bar first. Unmoved + j7 lag ~0.8 = blocked way; unmoved + tiny lag = missed the
  bar (3-5 mm deeper). Never probe away from the asked heat change.

## Faucets (side lever: thin rod on a hub beside the column; 20 tasks)
- Look first (already running in 3 tasks): blue torso points under the spout, hue 170-260, sat >= 0.15 (~80-440 px/camera on, 0 off,
  12 tasks; far: > 0.45, seen once); it read 0 with the hand on the lever (2 episodes): back off 7 cm, then count.
- Rod top swept sideways AWAY from the column = ON, back toward it = OFF (all 20); pulls, pushes to the wall, presses
  down left the flow alone. Fore/aft = temperature only (5 tasks): wall = cold, robot = hot, ~45 deg (2 tasks).
- Park with the rod ahead within ~4 cm of the arm axis (column side); yaw 0-30 deg TOWARD the column, pitch 0-40; a rod
  14 cm aside stalled, a far-side lever or ON-ward yaw hit the gooseneck. Plan by `K.ik` seeds + `K.line_qs` +
  `K.clearance` on a cropped cloud, <= 40 candidates per exec (ik_budget).
- Hand CLOSED (open fingers stand +-4 cm and hit the hub), closing axis VERTICAL: R = `K.rot_forward(p, y) @
  K.axis_rot([0, 0, 1], pi/2)` (6 tasks; plain rot_forward rode over the rod). Contact: TCP 1.5-2 cm past the rod front
  (+0 passed in front twice), 2.5-4 cm below the rod top (1.6-2 rode over, 2 tasks), start 2-3 cm on the sweep-start side.
- Sweep one straight line, 13-15 cm at 0.03-0.06 m/s, correct=0, max_err=None; the hand makes about half, pushes yaw the
  base; a rod tilted 14-20 deg gave no water. A stall can be the ON stop (3.6 cm, water on, seen once): back off, count
  blue; still 0 = resistance: repeat the SAME push deeper and longer (worked again); never fore/aft or grip-rotations
  (lost 13-55 s in 6 tasks). Full length, no stall = no contact: go deeper/lower. Leave closed, straight back.
- Spout swing (3 tasks): pinch the pipe from above, `K.rotate_about` the column axis (pivot = column front + half its
  width, constant tracked radius), `K.plan_arc` first (returns (qs, angle)); "right" = tip to the robot's right.

## Probing an unfamiliar control
- Wrist close-up (part, axis, precondition); plan offline: `K.move_path(plan_only=True)` returns (qs, clearance), no
  .get('ok'); it, `K.plan_arc` and partial `K.rotate_about` raise IKFailed on an unreachable first step: try/except.
  One gesture per exec, back 0.2 m, wait 0.5 s, judge; partial = more travel the same way; switch after two full fails.
