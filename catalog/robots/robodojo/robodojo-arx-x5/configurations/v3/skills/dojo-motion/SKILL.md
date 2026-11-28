---
name: dojo-motion
description: Moving the ARX X5 arms with kinex.lib.dojo - frames, TCP and gripper axes, bounded numpy IK and its flip option, reach, joint stops, speeds, straight-line, tilting and time-varying TCP paths, up-over-down transits with obstacle checks, two-arm execution, contact detection from joint lag.
---
# Arm motion on the RoboDojo station

## Robot facts (device profiles and URDF; verified in every recorded episode)
- World `world:base`: x to the robot's right, y forward (away from the robot), z up. Arm bases at the
  two front corners, rotated +90° about z (arm x = world +y). `D.base_T(side)` reads them.
- Home = all joints 0: TCP about 0.25 m in front of the base and 0.155 m above it, pointing forward.
- TCP = finger-pad centre, 0.15 m along flange x. Flange x = approach, flange y = finger-closing axis.
  `D.fk(side, q)` is the 4x4 TCP pose in world (columns: approach, closing axis, third).
- `D.down_R(yaw, tilt)`: pointing down, fingers closing along world heading yaw; `D.side_R(heading,
  pitch)`: side approach pitched down; `D.grip_R(approach, closing)`: anything else.
- `D.ik(side, p, R, seed)` returns joints for exactly R (flip=False). flip=True also tries R turned a
  half turn about the approach (same grasp for an EMPTY gripper; joint6 spans only ±3.14) and keeps the
  smaller joint travel. A flipped solution turned a held mug upside down and spun open fingers into a
  cup: never flip with something in hand. `ik_down`, `reachable`, `move_to(yaw=)` with an empty
  gripper and `pick` flip on purpose; read the rotation they used back with `D.fk` or `pick()["R"]`.
- Joint range: the URDF's ±10 rad is not real. joint4 stops near −2.26; joint5 stops near ±1.55 (one
  arm stopped at +1.578 and threw a key; −2.06 and −3.02 targets stopped at −1.52 / −1.54). `D.ik` stays
  inside `D.Q_LO..Q_HI`; `D.send` refuses (ValueError) only targets beyond the measured stops (joint4 < −2.26,
  joint5 beyond ±1.578, joint6 beyond ±3.14), so keep hand-made joints inside `Q_LO..Q_HI`. A `far_posture` warning means the solution swings the
  arm through the workspace (an unbounded branch once dropped an object over the wrong basket).
- Joints track within 1e-3 rad when free at VMAX 3 rad/s, AMAX 10 (speed=1); near 5 rad/s they lagged
  their plan by 0.18 rad. On
  contact the joints lag and the TCP stops short while the wait still says ok: `D.execute` reports the
  lag as `err` and ok=False above 0.012 rad (a collision showed 0.023 rad, a stall 1.7 cm short 0.029).

## Reach (kinematics + episodes)
- Reach is a distance from the arm's base, nearly the same in every heading: straight down at ~3 cm
  above the table to ~0.50 m; leaned 0.2 rad to ~0.55 m, 0.3 rad to ~0.575 m (more lean adds nothing);
  each ~2.5 cm shorter at 8 cm up; about 19 cm up only ~0.4 m.
- Pitched approaches reach farther: 45° pitch ~0.7 m ahead. At the edge of straight-down reach lean
  0.2–0.3 rad away from the base: `D.lean_R(side, p, yaw, tilt)` (worked in 3 tasks); prefer a yaw at
  right angles to the base→target heading, otherwise the open fingertips sit at different heights
  (±13 mm at 0.3 rad). `D.pick(..., R=lean)` hovers back along the leaned approach. Side grasps: level works far out; near an
  arm's base they needed 30–35° pitch. Tilting the tool 0.15–0.3 rad rescued straight-down places at
  the edge of reach.
- Check every pose of a stage with `D.reachable` / `D.ik` before moving (a failed IK costs only wall
  time); the arm on an object's side picks it, cross-side jobs go through a relay (dojo-two-arms).

## Procedures
```python
q = await D.joints("left")
r = await D.move_to("left", [x, y, z + 0.08], yaw=yaw)          # joint-space, fastest
r = await D.move_to("left", [x, y, z], line=True)               # straight line, keeps rotation
r = await D.transit("left", p, hang=depth, boxes=[wall])   # up above the boxes, across, down; all checked
plan_l = D.plan_line("left", q, p_l, R_l)                       # plans are [(t, q)], no I/O
plan_r = D.delay(D.plan_joint(await D.joints("right"), q_r), await D.joints("right"), 0.4)
r = await D.execute({"left": plan_l, "right": plan_r})          # both arms, waits, verifies
plan = D.plan_tcp_path("right", q0, lambda t: (p_of(t), R_of(t)), T)   # moving goal / helix / turn
```
- Joint moves are fast but their path is not straight and dips between equal-height poses. Near
  objects use `plan_line` / `transit`. `D.lowest(side, plan, region, hang=)` gives the lowest
  TCP/wrist/elbow point (with a held object's depth); `D.clear_of(side, plan, boxes, hang)` checks the
  gripper, fingertips, arm links (every 3 cm, +3 cm for their radius) and held object against measured
  boxes — use it, not `lowest`, when an upper arm or forearm passes over a tall object.
- `plan_line` re-times itself when joints would turn fast and says so when it slows more than 2x:
  that usually means a wrist roll you did not intend. Plan errors name the joint that jumps.
- After a move that may touch something, compare `err` and the TCP with the target. Contact through a
  held tool shows no joint lag; a stall can also be the arm at its reach limit (no contact).

## Timing that worked (sim seconds)
- Home → above a table object 1.0–1.4 s; 8 cm straight descent/lift 0.3–0.7 s; transfers of ~1.5 rad
  1.0–1.6 s; return home 1.0–2.2 s. `speed=` scales VMAX/AMAX; `D.CARRY_SPEED` for held objects.

## Open questions (report as `HYPOTHESIS <id>: <result> (<observation>)`)
- STOPS: joints 1–3 stops and joint4's upper stop are unmeasured; joint4 = 2.29 was reached once.
