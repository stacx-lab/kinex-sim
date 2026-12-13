---
name: kitchen-navigation
description: Drive the PandaOmron base between work poses in a kitchen - base footprint and turn swing, survey order at t=0 with an empty hand, constant-heading routes with no loaded turns, carrying held items (K.tuck at the current y near fixtures, K.carry_to / K.carry_turn, 3 return values, scaled leg timeout), routes past open doors, islands and stools, stalls, shoves and false arrivals, odometry bookkeeping (arm motion moves the base too), torso moves, wall cabinets, reach envelope and parking by offline planning.
---
# Navigation and parking

## Base facts
- Footprint (base box from the base origin): x -0.75..+0.22 (front 0.22 m ahead), y +-0.40, top z 0.45. Turns pivot
  0.21 m behind the origin: an in-place turn sweeps the corners through r ~0.67 m about that axis, the tucked hand/item
  ~0.6 m ahead. Check legs/turns with box + hand + held item, not the origin (a rear corner hit an island end 0.56 m
  past it; seen once: a held bowl hit an open door on a "clear" leg - add the item with `K.slab`). The base box passes
  under open fridge-door bottoms (3 tasks).
- `K.drive_to(x, y, yaw)` (odom) returns (odom, status). 'arrived' = within tol 0.02: 0.5-2 cm short (20+ tasks);
  short_m 0.02-0.05 printed when it stops improving; plan arm targets from the RETURNED odometry. Contact reads as
  arrival (no stall test < ~5 cm from the goal): a hand on an appliance, a dragged door, a base on an edge gave
  'arrived' short_m 0.03-0.045 (4 tasks): short_m >= 0.025 = look first. Seen once: a push into an edge = 'timeout'.
- A yaw change in `K.drive_to` turns WHILE translating: legs stalled on counters/stools or drifted 0.3-0.75 m off the
  line (4 tasks). Turn in place (`K.drive_by(0, 0, dyaw)`; >95 deg runs in 90 deg steps, pass exactly +-pi), then drive
  at constant heading. 90 deg: ~3 s empty, 4-6 s at carry ramps. `K.drive_path` stops at every waypoint.
- "stalled" = no progress for 0.8 s: look at the blocked side, re-plan, never re-issue into it; carry turns said
  'stalled' mid-turn (2 tasks): yaw right, nothing touching = go on. Scan 'timeout' at 4 s = 1-2 deg short (5 tasks).
- Odometry is mm-accurate and tracks shoves: reaches, pushes and door contacts moved the base 4-27 cm and yawed it 1-8
  deg (10+ tasks); seen once: arm motion with NO contact turned it 0.016 rad (6 mm at 0.4 m). Keep points in odom
  (`K.to_odom`), convert with `K.to_base` from a fresh `K.odom()` before every fine move; re-measure after shoves.
- `K.torso_to(h, block=False)` lifts (0.1 m/s) during empty drives (6 tasks); TCP moves wait for it in the same exec
  only; `K.arm_to`/`K.arm_path` never wait; lowering lowers the hand. Two waiting K calls at once were rejected.

## Survey at t=0, empty hand - in this order
1. Torso cloud at the start pose, no motion: mark the counter ahead, open doors beside, side furniture, wall cabinets
   over the hand. Joint-1 sweeps, the first scan turn and a torso raise hit an open door or side furniture (3 tasks).
2. Free the base: start poses often touch the counter - straight back >= 0.1 m (shorter back-offs, 3-6 cm strafes
   stalled, 6 tasks), else strafe away. Unseen counters close behind stalled 0.4 m back-offs or the first scan turn and
   shoved the base (7 tasks): back off in steps watching the status; turn only with r ~0.7 m free round the axis.
3. Look 360 deg: base still, joint-1 sweep of a compact raised posture to +-2.25 rad (4-15 s; +-1.6-1.75 missed
   targets behind, 2 tasks; works when open doors box the base in), not under wall cabinets; or back off 0.35-0.45 m,
   `K.tuck()`, `K.scan_around(60, 3)` (8-10 s, ~180 deg; (60, 6) full circle 17-22 s). It turns with the arm as it is
   (an out arm pushed doors shut) and a stalled step ends it with a partial view: check the `scan_around_stalled`
   line / the `views` count (2 tasks). Save P, C (odom) to a file in the same exec (a re-run survey costs ~17 s).
4. Find every target, destination and route leg before the first grasp (skipping it, searching while holding or a
   remembered route cost 7 episodes; destinations behind found only so, 2 tasks); target unseen and a closed unit ahead:
   open THAT first (2 tasks). Subgoals at locations unknown at t=0 (cabinet contents) go FIRST: a cabinet never found
   lost one episode, known-location order then won. Still empty-handed, open destination doors and pre-turn.
- Route map: survey points z 0.08-1.3 m on a 5 cm grid = obstacles, seen floor = free; check gaps against the box (0.8 m
  wide) plus the hand; a leg backward or sideways is free only if the map says so (torso cameras see ahead). Dining
  counters (islands with stools, 6 tasks; deep runs, 2): measure the depth and where the items sit.

## Routes and carries
- Constant-heading legs seen free in the map. Unseen obstacles beside or behind a leg (counter, island corner, stool,
  open door) stalled carries (5 tasks); the jolt dropped the item in 3. No arm moves during base moves, no arm pre-pose
  before parking: arms swung into open doors and shut them (4 tasks). Seen once each: a strafe with the hand's approach
  axis along the motion lost a cup (closing axis along it); a default-tucked flat item (~0.5 m ahead at ~1.0 m) carried
  past stool backrests was knocked off (route round them or lift the hand).
- Tuck: near a fixture (fridge/cabinet interior, beside a door) pull straight back along -approach until the hand is
  out, then `K.tuck(P=cloud)` at the CURRENT y (default): `K.tuck(y=0)` slid held items sideways into door handles
  (2 drops, 2 episodes); the pull-back held. Centre y only in free space, before a turn. `K.held_pixels()` before AND
  after the tuck (a ref after a silent loss read ~738), hand >= 0.2 m clear of surfaces.
- `od, st, px = await K.carry_to(x, y, yaw, ref_px=ref)` - THREE values. Its timeout scales with the leg (1.5 x length /
  vmax + 4 s, >= 10 s): a carry 'timeout' = blocked or slowed - look. Keep the defaults (vmax 0.3, accel 0.2, wmax 0.4):
  legs at vmax 0.35-0.45 / accel 0.25-0.3 dropped items (5 tasks); faster held only with centred grips.
- Loaded turns: ZERO for round or loosely held items (they fell in carry_turn steps, px straight to ~738, no 'slipping'
  first: a centred, rolled onion 2/2, fruit too; items low/by an end, unrolled or 0.37-0.4 m out, 6 tasks); at most ONE
  quarter turn otherwise (8 carry turns with tucked, centred grips held; long items gripped along their axis 6/6). Grip
  in the hand orientation the place needs, turn the base empty-handed first, keep the pick heading (back out, strafe),
  park beside the target and swing only the arm (held 4/4, 2 tasks). A turn: tucked at y ~0, >= 0.35 m clear of front
  AND side counters (carry_to turns a yaw > 0.35 rad in place FIRST, where it is): back off with yaw=None, then
  `K.carry_turn(dyaw, ref_px=ref)` (<= 95 deg per step: a quarter turn from a drifted heading is one step).
- After every leg: 'slipping' - set down, re-grip; 'dropped' - look; 'stalled' - contact. carry_to misses contacts (a dish
  swung a door, a strafe hit a door, 3 tasks): px rising > 20 %, TCP off the tuck pose. Torso fixed in legs (3 drops).
- Open doors (fridge, cabinet, microwave) block every later leg, strafe, turn and sweep (8+ tasks: doors swept shut,
  items knocked off; French-door panels along the base hit by turns/strafes, 4 hits, 1 drop in one task): add panels
  and bins with `K.slab`, plan box + hand + item; back straight out until the hand is >= 0.15 m behind the free edge;
  turn >= 0.6 m outside the door ends, AWAY from the swept side; under open wall-cabinet doors keep the hand low.
- Islands: a target > ~0.85 m across needs a drive round; pass the counter-top run's end with the box + 0.1 m. Stools
  under the overhang are invisible from the near side and stalled strafes (2 tasks): look from the end or by wrist,
  strafe >= 0.2 m outside, go straight in; parks 2.5-6 cm from stools worked (3 tasks), hand >= 9 cm above their backs.

## Parking (plan it; planning costs no sim time)
- `K.reach_options(target, offsets=[(dx, dy), ...], pitches=(..., 90), rolls=...)` ([] = out of reach) checks postures,
  not clearance: verify with `qs, cl = await K.move_path(..., plan_only=True)` - a TUPLE (`.get('ok')` crashed 2 tasks);
  ok:false is only printed (cl < min_clear), an unreachable leg raises IKFailed; IK budget 100 s per program. Doors:
  `K.plan_arc` per offset (seen once: away-from-hinge parks planned bigger arcs). Park once where all points reach.
- Envelope (torso 0-0.3): comfortable 0.45-0.67 m from the arm axis, top-down 0.73-0.78 m, pitched 30-60 deg ~0.85 m
  (torso 0.3), >= 0.89 m failed (5 tasks); < 0.3 m ahead too close for top-down or pitched grasps (3 tasks). Seen
  once: steep reaches at full torso folded links 3/4 into the robot's upper body (unmodelled), base yawed 4 deg.
- Hand under wall cabinets at the start: first arm motion = a checked straight move DOWN (`K.move_path(..., P=P)`);
  joint moves hit the underside and shoved the base up to 13 cm (4 tasks). TCP >= 0.3 m below a measured underside.
