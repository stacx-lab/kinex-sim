---
name: kitchen-navigation
description: Drive the PandaOmron base between work poses in a kitchen - dead zone, stalls, turning only away from counters and in 90 deg steps, constant-heading carries, odometry bookkeeping, finding a named counter or cabinet, reach envelope and parking by offline planning.
---
# Navigation and parking

## Facts (verified over several tasks)
- `velocity` takes normalized twists (1 = 1 m/s, 1.5 rad/s); the base stops 0.5 s after the last twist; dead zone:
  real speed is about |cmd| - 0.26. `K.drive_to(x, y, yaw)` compensates and returns status arrived/stalled/timeout;
  a stall is contact or a blocked side - do not loop on it, re-plan from the measured odometry.
- base:base's origin is 0.21 m ahead of the turning axis (a 180 deg turn swings it 0.42 m). `K.drive_by(0, 0, dyaw)`
  turns about the axis and splits turns over 95 deg into 90 deg steps (a half turn in one go stalled and went the
  wrong way).
- Turning next to counters gets blocked and, with the arm out or an item held, knocked and dropped items (two
  episodes lost). Back off at least 0.35 m (0.2 m was not enough) and tuck the arm before turning; carry at constant
  heading (sideways and forward/back moves) with `accel=0.3`.
- Backing straight up stalled at about 0.19 m in some layouts (no rear camera); a sideways strafe was free.
- Odometry is relative to the episode start, accurate to millimetres and tracks contact shoves: store scene points in
  odom (`K.to_odom`) and convert with a fresh `K.odom()` before each reach.
- The torso moves about 0.1 m/s; `K.torso_to(h, block=False)` lets it rise during a drive.

## Finding a counter, cabinet or appliance
- Survey without turning the base: swing joint 1 with the base still (about 4 s per side) and merge the wrist clouds,
  or back off 0.35 m and `K.scan_around(±45-60, n)`. A z-histogram 0.85-1.0 m outside the start counter shows other
  counter tops; "dining counter" was an island or peninsula with stools.
- An upper cabinet door opened 90 deg looks like the side panel of a tall unit: `K.pixel_point` into the gap - an
  interior about 0.4 m behind the face means an open cabinet. Upper cabinets above counters: keep the torso at 0 and
  the hand at or below about 1.05 m under them (the wrist hit cabinet undersides three times).

## Parking (plan it; it costs no sim time)
- Fixtures right at the start pose were too close in every door, drawer and knob task: back the base 0.25-0.4 m first,
  arm still, and move the arm only after the base stopped.
- `g = K.park_for(target, ahead, side, odom_now=od)` gives the pose for `K.drive_to(*g)`;
  `K.reach_options(target, offsets=[(dx, dy), ...])` lists base offsets / torso heights / pitches that reach it; for an
  arc (door, spout, knob) compare offsets with `K.plan_arc`. Park once where every point of the subtask reaches
  (lid, jar and switch from one pose; item and plate from one strafe) instead of driving between steps.
- Reach envelope at torso 0: top-down TCP about 0.73-0.78 m from the arm axis at counter height; comfortable placing
  about 0.45-0.6 m ahead; forward pushes 0.45-0.88 m depending on pitch; nothing below about 0.2-0.3 m.
- Arm swings started during a drive bulge forward mid-path: delay them until the base has backed away, and check the
  sweep (`K.clearance`) at the planned base pose.
