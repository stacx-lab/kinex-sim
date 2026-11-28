---
name: kitchen-navigation
description: Drive the PandaOmron base between work poses in a kitchen - dead zone, stalls, turning clearance, odometry bookkeeping, survey turns, reach envelope and where to park relative to counters and appliances.
---
# Navigation and parking

## Facts (verified over several tasks)
- `velocity` takes normalized twists (1 = 1 m/s, 1.5 rad/s); the base follows the latest twist and stops 0.5 s after
  the last one, so a controller must re-send every 0.05-0.1 s.
- Dead zone: real speed is about |cmd| - 0.26 (0.3 -> 0.05 m/s, 0.6 -> 0.34, 1.0 -> 0.73); a proportional
  controller without compensation crawls to a stop short of the goal (seen in five tasks: 75 % of a move in 6 s,
  2 cm in 1.5 s). `K.drive_to(x, y, yaw)` adds the dead zone back and stops on arrival, timeout or stall.
- base:base's origin is 0.21 m ahead of the turning axis: turning in place swings the origin (0.42 m for 180 deg).
  `K.drive_by(0, 0, dyaw)` turns about the axis without extra translation.
- Odometry is relative to the episode start and accurate to millimetres, including shoves from arm contacts.
  Store scene points in odom and convert with a fresh pose before each reach.
- Turning or strafing close to counters gets blocked (the rear hit a counter corner in two tasks; strafing beside a
  counter stalled after ~10 cm): back away at least 0.2-0.6 m before a large turn. `K.drive_to` reports
  status "stalled" - do not loop on it; re-plan from the measured odometry.

## Procedures that worked
- Survey turn: back up a few cm, then `P, C, ims = await K.scan_around(45, n)` (turns in place in 45 deg steps,
  returns odom-frame points and the images); turn first toward the side not seen in the start images (sign of the step).
- Long leg: `K.drive_to` (or `K.drive_path(waypoints)` around furniture) with vmax 0.5-0.7 m/s and a timeout.
  To pre-pose the arm during the drive, `await K.send_arm([q], [T])` (does not wait) just before it - only when
  the arm's sweep stays clear of furniture.
- Carrying an object: `accel=0.3` (ramped), low speed, check the wrist image after every leg.
- Fine positioning: the base stops 1-3 cm short; do not re-drive for that - shift the arm targets using the measured
  odometry.

## Where to park (reach envelope at torso 0)
- Top-down TCP reach about 0.73-0.76 m ahead of the base origin at counter/tray height; comfortable placing at about
  0.45 m ahead of the arm base.
- Forward/down pushes: TCP 0.45-0.88 m ahead of the arm base; nearer needs backing up.
- Raise the torso (0..0.34 m, about 0.1 m/s; `K.torso_to(h, block=False)` lets it rise during a base move) for high
  shelves and cabinets; lower it to 0 for low swings and low presses.
- Fixtures right at the start pose were usually too close: knobs, drawers and doors needed the base backed 0.25-0.4 m
  first, with the arm moved only after the base stopped. `g = K.park_for(target, ahead, side, odom_now=od)` gives the
  pose for `K.drive_to(*g)`; `K.reach_options(target)` lists torso/pitch pairs that reach it (no sim time).
- Door finishing: `K.orbit_about(hinge_xy, angle, 5.0)` drives the base on a circle about a hinge while the arm holds a
  handle (`K.hold()` first); it stops with "arm_strain" if the arm is pulled off its posture.
- Check the target's far extent against reach BEFORE parking (a tray centre 0.80 m ahead was out of top-down reach).
