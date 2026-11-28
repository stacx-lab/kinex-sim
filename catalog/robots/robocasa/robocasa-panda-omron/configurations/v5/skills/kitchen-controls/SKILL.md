---
name: kitchen-controls
description: Actuate kitchen controls with the PandaOmron - appliance buttons and keypads (microwave START, coffee machine, blender; K.press with depth and back-off), front-panel and top-mounted knobs (stove, wall oven, toaster oven, stand-mixer dial) with K.turn_wrist, faucet levers (on/off/temperature), sink spout swings, kettle and toaster levers, scales, preconditions, task order, and probing an unfamiliar control.
---
# Buttons, knobs, dials, levers, faucets

## When a control registers; task order
- Knobs, dials, levers, faucets, spouts, kettle switches: mid-motion, in contact, no back-off. Seen once (top knob,
  composite): no end mid-turn, it fired as the opened hand lifted off - open and lift 0.12 m before re-turning.
- Appliance buttons fired at the end of the press stroke or in the back-off (2 tasks each), never during a hold; presses of 1-1.4 s did
  nothing (6 tasks): keep `K.press(point, R, depth, back=0.22)` inside `try/except K.EpisodeEnded` in one exec.
- No order in the instruction (12 tasks): placements first, control last - success fires mid-gesture once all goals
  hold. Ordered/timed ("turn off, wait N timesteps, then move"; 3 tasks): follow the order, survey or fetch during the
  wait (N/20 s); success fired at the final placement. Knob 10-18 s, faucet 4-9 s, mixer ~19 s: keep twice that.
- Preconditions: blender lid seated; microwave door shut (START failed open; the end may come on the later seam push);
  kettle switch: lid flat; mixer: dial state persists with the head open, the end fires once the head is FULLY closed (3
  episodes; it rested 6-9 deg open on items once: check the head-top slope, press its free end at 0.03 m/s, correct=0).

## Find, measure, press
- Torso cameras could not read labels, icons, keys or dot diagrams (7 tasks; guessed keys failed): wrist close-up
  0.08-0.16 m out + `K.crop_png(..., scale=5-12)`, image turned with the hand roll (90/180 deg), sides by `K.pixel_point`.
  Microwave START = the diamond-icon key: lower right under the dial twice, bottom-left on a keypad once - read it.
- Depth of a control = median / histogram peaks of its own points, never a low percentile (finger streak pulled fronts
  3-7 cm near); hand right over it: `K.drop_robot(..., streak=0)`. Raised buttons: points 2-20 mm in front of a
  `K.fit_plane` panel fit. Blender: the small light power-icon button by the dial, never the dial.
- Press depth past the face, correct=0: buttons 0.02-0.035 m (a 1.3-2.4 cm stall = contact; ok:false/short_m expected),
  kettle lid button 0.02, switch 0.03, stiff kettle lever 0.07. Panels: level or 10-40 deg pitch, closing axis vertical,
  `direction=` into it. K.press's pre-move is an unchecked move_tcp (3.0-4.4 rad sweeps missed 1.1 m or cost 4 s, 6 tasks;
  IKFailed off the planar branch): first `K.arm_to` a checked `K.ik`/`K.planar_ik` pre-pose 5-10 cm out, near current q.
- Toaster lever (2 tasks): the lever on the bread's slot half; closed hand, pitch 45, TCP 1.6-3 cm over the tab, 9-10 cm
  straight down over ~1.5 s (stalls ~2 cm short = down). Seen once: it popped by itself 23-29 s later - use the wait.
- Scales (2 tasks): nothing to press; aim the ITEM centre (wrist view) at the pad centre - 4-5 cm off never counted once.

## Knobs and dials (front-panel stove 13 tasks, wall oven 1, toaster oven 3, stand mixer 2)
- Which: 2x2 dot diagram per stove knob (dark dot = its burner, top row = rear), wrist view 0.15-0.2 m out, rot_forward
  10-15; the knob in front of a burner was another burner's or the oven TIMER (9 tasks). Lit = flame + pointer end (white
  mark; off = up), read 7-9 cm out; bar tilt misled once (lit at ~200 deg looked vertical). Toaster oven: read the labels (TIMER
  was upper, TEMPERATURE lower in 3 scenes); wall oven: TEMPERATURE = right end knob (seen once; too close: base back, torso, arm).
- Park for a level grip: stove knob front 0.48-0.54 m ahead (11 tasks; 0.45 straight ahead: j4/j5 at limits); mixer dial
  0.43-0.47, torso 0.3, strafed to the head side (2 tasks); toaster-oven knobs from the start pose (3 tasks). Seeds from
  `K.reach_options(knob, pitches=(0,), yaw_deg=<into panel>, rolls=(0, 180), offsets=[...])` beat `K.FLIPPED_WRIST_2`.
- Grasp along the shaft, closing across the bar (SVD of its front 4-7 mm slab); pre-pose 8 cm out, open, in at 0.04-0.1
  m/s to bar front + 3..5 mm. Roll at planning (late rolls cost 2.4-5 s, 3 tasks): R = `K.axis_rot(approach, -bar_angle)
  @ base`, seed j7 - bar_angle; j7 + turn must stay inside +-2.8. CCW base `K.rot_forward(0) @ diag(-1,-1,1)`: j7 +0.5..0.95
  (5 tasks); CW base plain `K.rot_forward(0)`: j7 -2.1..-2.5, ample CW room (2 tasks). Beyond it: release, re-fit, regrip.
- Turn: `K.turn_wrist(angle, 1.3-3.0, correct=0)`, + = clockwise seen from the front; raises unmoved at a j7 limit.
  - Stove ON = CCW -1.2..-1.45 rad, fired mid-turn (11 tasks); CW from off is blocked. Heat levels lie CCW from off and
    fire on entering the band (low within -0.9 over 2.5 s, medium within -1.4; once each); lower heat ~1 rad CW.
  - OFF = CW by the pointer's CCW angle from up in [0, 360) + 3-5 deg (77-206 deg, 4 tasks); never the shorter way.
  - Oven / toaster-oven temperature or timer up = CW, fired at +0.87..+1.4 rad (4 tasks); toaster-oven max from WARM
    ~190 deg (seen once). Mixer dial CW: +1.55 or 2 x +0.8 (2 episodes), grip across its ridge.
- Top-mounted cooktop knobs (2 tasks): label map via `K.view_from_above(label, 0.10-0.15)` + crop scale 8-12; hand down
  `K.rot_down(close_yaw across the bar)`, TCP knob top - 3..4 mm, close 0.6 s, `K.turn_wrist(-1.3)` = CCW from above = ON.
- No end after a turn: zoom or re-fit the bar first. Unmoved + j7 lag ~0.8 = blocked way; unmoved + tiny lag = missed the
  bar (3-5 mm deeper). Never probe away from the asked heat change.

## Faucets (side lever: thin rod on a hub beside the column; 18 tasks)
- Rod top swept sideways AWAY from the column = ON, back toward it = OFF (all 18); pulls, pushes to the wall, presses down
  left the flow alone. Fore/aft = temperature only (5 tasks): wall = cold, robot = hot, ~45 deg (2 tasks).
- Park with the rod ahead within ~4 cm of the arm axis (column side); yaw 0-30 deg TOWARD the column, pitch 0-40; a rod
  14 cm aside stalled, a far-side lever or ON-ward yaw hit the gooseneck/spray head. Plan by `K.ik` seeds + `K.line_qs` +
  `K.clearance` on a cropped cloud, <= 40 candidates per exec (ik_budget).
- Hand CLOSED (close right after any release: open fingers with a vertical closing axis stand +-4 cm and hit the hub),
  closing axis VERTICAL = thin side along the sweep: R = `K.rot_forward(p, y) @ K.axis_rot([0, 0, 1], pi/2)` (4 tasks;
  plain rot_forward laid the hand along the sweep and rode over the rod).
- Contact: TCP 1.5-2 cm past the rod front face (+0 passed in front twice, +1.1 slid off once, +0.8-1 worked twice),
  2.5-3.5 cm below the rod top (1.6-2 cm rode over it, 2 tasks), start 2-3 cm on the sweep-start side; approach leg with
  max_err ~0.01 (a 2.5 cm-high landing printed ok). OFF on a tilted rod: re-slice it, start beyond its top.
- Sweep one straight line, 13-15 cm at 0.03-0.06 m/s, correct=0, max_err=None; the hand makes about half, pushes yaw the
  base (2 tasks); a rod tilted 14-20 deg gave no water. Stall after 2-3 cm = resistance: repeat the SAME push deeper and
  longer; never switch to fore/aft or grip-rotations (lost 13-55 s in 6 tasks; hub `K.rotate_about` failed in 2). Full
  length, no stall = no contact: go deeper/lower. Leave closed, straight back first.
- Verify by the stream, not hand travel: blue points under the spout in torso clouds (hue 170-260, sat >= 0.15; ~80-400
  on, 0 off; 7 tasks). For clearance cut a 2.5 cm cylinder around the stream, keep the spout head.
- Spout swing (3 tasks): pinch the pipe from above, `K.rotate_about` the column axis (pivot = column front + half its
  width, constant tracked radius), `K.plan_arc` first (returns (qs, angle)); "right" = tip to the robot's right.

## Probing an unfamiliar control
- Wrist close-up (part, axis, precondition); plan offline (`K.plan_arc`, `K.move_path(plan_only=True)`: check ok); one
  gesture per exec, back 0.2 m, wait 0.5 s, judge; partial = more travel the same way; switch after two full-depth fails.
