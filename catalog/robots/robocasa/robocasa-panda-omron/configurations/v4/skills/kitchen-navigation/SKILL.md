---
name: kitchen-navigation
description: Drive the PandaOmron base between work poses in a kitchen - survey at t=0 with an empty hand, constant-heading routes with few turns, carrying held items (K.carry_to / K.carry_turn), islands and stools, stalls and start-pose traps, odometry bookkeeping, wall cabinets, reach envelope and parking by offline planning.
---
# Navigation and parking

## Base facts (verified over several tasks)
- `K.drive_to(x, y, yaw)` (odom) returns (odom, status) and also stops "arrived" within 2.5x tol once it stops
  improving (`short_m`): arrivals end 1.5-5 cm short - plan arm targets from the RETURNED odometry. With `accel` the
  start is ramped but the stop at the goal is abrupt, and `K.drive_path` stops at every waypoint: each leg end jolts.
- `K.drive_by(0, 0, dyaw)` turns about an axis 0.21 m behind the origin; turns over 95 deg run in ceil(|dyaw|/90 deg)
  steps (pass exactly +-pi: 181 deg ran as 3 steps, 11.3 s vs 7.4 s). 90 deg costs ~3 s empty, 4-6 s at carry ramps (~2 m of driving).
- Base front ~0.15 m ahead of the origin; start poses often touch the counter: back-offs (0.1-0.2 m) and strafes
  (3-6 cm) stalled there (6 tasks). First move straight back >= 0.1 m, else strafe away from the blocked side.
  "stalled" = no progress for 0.8 s: look at the blocked side, re-plan from odometry, never re-issue into it.
- Odometry is mm-accurate and tracks shoves: reaches and contacts yawed the base 1-8 deg and moved it up to 0.3 m (9
  tasks; pre-reach odom missed a grasp by 6 cm). Keep points via `K.to_odom`; re-read `K.odom()` before fine arm moves.
- `K.torso_to(h, block=False)` lifts (0.1 m/s) during a drive; TCP moves wait for it (joint-space `K.arm_to`,
  `K.arm_path`, `K.turn_wrist` do not); lowering also lowers the hand (seen once: into an island edge). One wait at a time: no asyncio tasks beside a drive.

## Survey at t=0, empty hand
- Find every target and the route to it before the first grasp: late surveys cost 14-69 s, turns while holding, or the
  episode (5 tasks). Choose the work heading, turn empty-handed, grasp by side reach so the carry needs few turns.
- Back off 0.35-0.45 m, `K.scan_around(60, 3)` (8-10 s, ends turned ~180 deg; full circle ~22 s); save P, C (odom) to
  a file in the same exec (a lost scan cost 17 s). View the images; depth reaches ~5.5 m - map that far. Beside the
  start counter: joint-1 sweep in a raised pose (4.6-12 s, not under wall cabinets); it cannot see behind.
- Route map (4 tasks): survey points z 0.08-1.3 m on a 5 cm grid = obstacles, seen floor = free; check every gap
  against the base width (an open door too close to an island blocked an approach).
- "Dining counter" was an island or peninsula, usually with stools; plates and cups sat near the STOOL side (4 tasks).

## Routes and carries
- Constant-heading legs (back, strafe, forward), few turns; check each new leg in the map or look along it first (torso
  cameras see only ahead): an unseen L-counter stalled a carrying base and the item fell. Turn only >= 0.35 m clear of
  front AND side counters (the rear swings; a corner pocket wedged a base until it backed out ~1 m), arm tucked.
- Holding: `ref = await K.held_pixels()` right after the lift; `K.tuck()` low and close (TCP 0.24-0.40 m ahead,
  z 1.1-1.25, lower under wall cabinets); one `K.carry_to(..., ref_px=ref)` per leg (vmax 0.3, accel 0.2) and
  `K.carry_turn(dyaw, ref_px=ref)` (accel 0.2, wmax 0.4). Items fell in 13 episodes: legs at accel 0.4-0.5 / vmax
  0.5-0.7, turns at accel 0.4 or wmax 0.8, hand high or ~0.6 m from the turning axis, no check between legs. Held:
  turns at accel 0.15-0.3, wmax 0.4-0.6 (6 tasks); centred grips on vmax 0.5-0.6 legs at accel 0.3 (3 tasks).
  'slipping' -> set it down and re-grip (kitchen-pick-place).
- Islands: a target > ~0.85 m across needs a drive round; the end = end of the contiguous counter-top run, pass it by
  ~0.6 m (2 tasks). Stool side (3 tasks): base front >= 0.15 m from stool legs, creep the last 0.1-0.2 m at vmax 0.1,
  stall_s 0.4, hand >= 9 cm above stool backs - or park beside the stools and reach sideways.

## Parking (plan it; planning costs no sim time)
- Before driving: `K.reach_options(target, offsets=[(dx, dy), ...], pitches=(..., 90), rolls=...)` (prints
  tried/found; [] = out of reach); for doors, knobs, spouts `K.plan_arc` from the grasp posture at each offset (it ends
  arcs pinned at a joint limit). Park once where every point of the subtask reaches; `K.park_for` keeps the heading.
- Envelope (torso 0-0.3): comfortable 0.45-0.67 m from the arm axis, top-down 0.73-0.78 m, pitched 30-60 deg ~0.85 m,
  >= 0.89 m failed (4 tasks); targets < 0.3 m ahead were too close for top-down or pitched grasps (3 tasks).

## Under wall cabinets
- Start poses often put the hand just under wall cabinets: first arm motion = a checked straight move DOWN
  (`K.move_path(..., P=P)`, `K.view_from_above(..., P=P)`); joint moves hit the underside and shoved the base up to
  13 cm (4 tasks). Keep the TCP >= 0.3 m below a measured underside (a hand-down wrist sits 0.26-0.30 m above the TCP).
