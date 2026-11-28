---
name: kitchen-navigation
description: Drive the PandaOmron base between work poses in a kitchen - base footprint and turn swing, survey at t=0 with an empty hand, constant-heading routes with few turns, carrying held items (K.carry_to / K.carry_turn, 3 return values), open doors, islands and stools, stalls, shoves and false arrivals, odometry bookkeeping, torso moves, wall cabinets, reach envelope and parking by offline planning.
---
# Navigation and parking

## Base facts
- Footprint (base box from the base origin): x -0.75..+0.22 (front 0.22 m ahead), y +-0.40, top z 0.45. Turns pivot
  0.21 m behind the origin: an in-place turn sweeps the corners through r ~0.67 m about that axis, the tucked hand/item
  ~0.6 m ahead of it. Check legs and turns with the whole box, not the origin: a rear corner hit an island end while
  strafing 0.56 m past it. Seen once: the base body passed under raised fridge-door bottoms.
- `K.drive_to(x, y, yaw)` (odom) returns (odom, status). 'arrived' = within tol 0.02: 0.5-2 cm short, no short_m (20+
  tasks); short_m 0.02-0.05 printed when it stops improving. Plan arm targets from the RETURNED odometry. Contact reads
  as arrival: < ~5 cm from the goal there is no stall test, so a hand on an appliance, a dragged door, a base on an edge
  gave 'arrived' short_m 0.03-0.045 (4 tasks): short_m >= 0.025 = look first. Seen once: a push into an edge = 'timeout'.
- `K.drive_to` with a yaw change turns WHILE translating: such legs stalled on counters/stools or drifted 0.3-0.75 m
  off the line (4 tasks). Turn in place (`K.drive_by(0, 0, dyaw)`; >95 deg runs in 90 deg steps, pass exactly +-pi),
  then drive at constant heading. 90 deg: ~3 s empty, 4-6 s at carry ramps. `K.drive_path` stops at every waypoint.
- "stalled" = no progress for 0.8 s: look at the blocked side, re-plan from odometry, never re-issue into it. Carry
  turns said 'stalled' while still turning, origin 14-18 cm off the pivot goal (2 tasks): read `K.odom()`; yaw right
  and nothing touching = go on. Scan/turn steps ending 'timeout' at 4 s are 1-2 deg short, harmless (5 tasks).
- Odometry is mm-accurate and tracks shoves: reaches, pushes and door contacts moved the base 4-27 cm and yawed it 1-8
  deg (10+ tasks). Keep points via `K.to_odom`; after any stall or shove re-read `K.odom()` AND re-measure the fixture
  before the next fine move (seen once: geometry measured before a shove caused 3 more stalls).
- `K.torso_to(h, block=False)` lifts (0.1 m/s) during empty drives (6 tasks); TCP moves wait for it in the same exec
  only (seen once: next exec planned at the old height); `K.arm_to`/`K.arm_path` never wait. Lowering lowers the hand.
  One wait at a time: gathering two waiting K calls was rejected (2 tasks).

## Survey at t=0, empty hand
- Find every target, destination and route leg 360 deg before the first grasp: searching/turning while holding, no
  survey, or a remembered route (layouts change per episode) cost 7 episodes. Named target or container not visible and a
  closed unit in front of the start pose: open THAT first (2 tasks: a room search and a full scan found nothing).
- Start poses often touch the counter: first move straight back >= 0.1 m (shorter back-offs and 3-6 cm strafes stalled,
  6 tasks), else strafe away. An unseen island/counter close behind stalled a 0.4 m back-off or the first scan turn and
  shoved the base (7 tasks): back off in steps watching the status; scan only with r ~0.7 m free around the turning axis.
- Back off 0.35-0.45 m, `K.scan_around(60, 3)` (8-10 s, ends ~180 deg turned; (60, 6) full circle 17-22 s; a stalled
  step ends it with fewer views); save P, C (odom) to a file in the same exec. Base still: joint-1 sweep to +-2.25 rad,
  raised pose, not under wall cabinets (wrist camera sees behind-left/right; +-1.6-1.75 missed targets behind, 2 tasks).
- Route map: survey points z 0.08-1.3 m on a 5 cm grid = obstacles, seen floor = free; check every gap against the box
  (0.8 m wide) plus the hand. Torso cameras see only ahead: a leg backward or sideways is free only if the map says so.
- Dining counter: an island or peninsula with stools (6 tasks) or a deep counter run without stools (2); plates and cups
  sat near the far/stool edge - measure the counter depth; beyond arm reach plan the drive round.

## Routes and carries
- Constant-heading legs (back, strafe, forward) seen free in the map, few turns. Unseen obstacles beside or behind a leg
  (counter, island corner, stool, open door) stalled carries (5 tasks); the jolt dropped the item in 3. Turn only in
  open floor >= 0.35 m clear of front AND side counters, arm tucked; no arm moves during base moves (shut doors, 2 tasks).
- Holding: tuck (kitchen-pick-place), `ref = await K.held_pixels()` with the hand >= 0.2 m clear of surfaces;
  `od, st, px = await K.carry_to(x, y, yaw, ref_px=ref)` - THREE values (2-value unpacking crashed programs). A yaw
  > 0.35 rad from now is turned in place FIRST, at the current spot: from a park beside a counter, back off with
  yaw=None, then `K.carry_turn(dyaw, ref_px=ref)` in open floor, then the legs. Keep the defaults (vmax 0.3, accel 0.2,
  wmax 0.4): legs at vmax 0.35-0.45 / accel 0.25-0.3 dropped items in 4 tasks; faster held only with centred grips.
  Prefer strafe/backward legs to turns: items fell in 90 deg carry turns held low/by an end, unrolled, or with the hand
  0.37-0.4 m out or off-centre (6 tasks); turn only tucked at y ~0.
- Status after every leg: 'slipping' - set down, re-grip (kitchen-pick-place); 'dropped' - look at once; 'stalled' -
  contact. carry_to cannot see contacts: a dish swung a door 44 deg and a hand pressed an appliance while it read
  'arrived' (2 tasks) - check px rising > 20 % and the TCP vs the tuck pose. Torso fixed during carry legs (3 drops on
  legs with it rising): set it before the lift or after parking.
- Open doors (fridge, cabinet, microwave) toward the robot are obstacles for every later leg (8 tasks: doors swept shut,
  items knocked off): plan legs against the panels and bins with box + hand; back straight out until the hand is >= 0.15
  m behind the free edge; turn >= 0.6 m outside the door ends, turning AWAY from the door side (the swept side).
- Islands: a target > ~0.85 m across needs a drive round; the end = end of the contiguous counter-top run; pass it
  with the whole box + 0.1 m (origin 0.7 m past worked; 0.56 m hit). Stools under the seating overhang are invisible
  from the near side: strafes along the row stalled on them (2 tasks) - look from the island end or by wrist first,
  strafe >= 0.2 m outside, then go straight in. Parks 2.5-6 cm from stool legs/backs worked (3 tasks); hand >= 9 cm
  above stool backs; or park beside the stools and reach sideways.

## Parking (plan it; planning costs no sim time)
- Before driving: `K.reach_options(target, offsets=[(dx, dy), ...], pitches=(..., 90), rolls=...)` (prints
  tried/found; [] = out of reach). It checks postures, not clearance or lines: verify the chosen approach with
  `K.move_path(..., plan_only=True)` (prints ok:false below min_clear). Keep grids small: IK is budgeted at 100 s per
  program (then IKFailed('ik_budget')); seen once: a 60-combo grid stopped after 12. Doors, knobs, spouts: `K.plan_arc`
  from the grasp posture at each offset. Park once where every point of the subtask reaches; `K.park_for` keeps heading.
- Envelope (torso 0-0.3): comfortable 0.45-0.67 m from the arm axis, top-down 0.73-0.78 m, pitched 30-60 deg ~0.85 m
  (torso 0.3), >= 0.89 m failed (5 tasks); targets < 0.3 m ahead were too close for top-down or pitched grasps (3 tasks).

## Under wall cabinets
- Start poses often put the hand just under wall cabinets: first arm motion = a checked straight move DOWN
  (`K.move_path(..., P=P)`, `K.view_from_above(..., P=P)`); joint moves hit the underside and shoved the base up to
  13 cm (4 tasks). Keep the TCP >= 0.3 m below a measured underside (a hand-down wrist sits 0.26-0.30 m above the TCP).
