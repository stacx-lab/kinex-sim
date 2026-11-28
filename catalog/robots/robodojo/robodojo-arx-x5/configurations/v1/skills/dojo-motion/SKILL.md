---
name: dojo-motion
description: Moving the ARX X5 arms with kinex.lib.dojo - frames, TCP and gripper axes, bounded numpy IK, reach map, joint stops, speeds, straight-line and time-varying TCP paths, two-arm execution, contact detection from joint lag, and collision-free transits.
---
# Arm motion on the RoboDojo station

## Robot facts (from the device profiles and URDF; verified in every recorded episode)
- World `world:base`: x to the robot's right, y forward (away from the robot), z up. Arm bases sit at
  the two front corners, rotated +90° about z (arm x = world +y). `dojo.base_T(side)` reads them.
- Home = all joints 0: TCP about 0.25 m in front of the base and 0.155 m above it, pointing forward (+y).
- TCP = finger-pad centre, 0.15 m along flange x. Flange x = approach, flange y = finger-closing axis.
  `dojo.fk(side, q)` gives the 4x4 TCP pose in world (columns: approach, closing axis, third).
- `dojo.down_R(yaw)`: pointing straight down, fingers closing along world heading yaw. yaw and yaw+π are
  the same grasp; `dojo.ik` tries both (flip=True) and keeps the smaller joint travel.
  `dojo.grip_R(approach, closing)` builds any other orientation (side grasps, pitched approaches).
- Joint6 (wrist roll) spans only ±3.14: about one turn. For down poses joint6 − joint1 sets the finger yaw.
- The URDF's ±10 rad is not the real range. Measured stops: joint4 commanded −2.5 stopped at −2.26;
  joint5 commanded +2.30 stopped at +1.58 (the arm left its path and threw the held key). Reached
  without trouble: joint4 +2.29, joint5 −3.14. `dojo.ik` only returns joints inside
  `dojo.Q_LO..Q_HI`; `dojo.send` refuses targets beyond the measured stops.
- The builtin `lib.kinematics` IK often exhausted its time budget on reachable poses; `dojo.ik` is a
  numpy solver (checked against the URDF model at first use, `dojo.fk_check`).
- Joints track trajectories within 1e-3 rad when free, up to ~5 rad/s. VMAX 3 rad/s, AMAX 10 rad/s²
  (speed=1) tracked in every episode. On contact the joints lag 0.07–0.17 rad and the TCP stops short
  while the wait still says ok: `dojo.execute` reports the lag as `err` and `ok=False`.

## Reach (offline from the kinematics and joint range; agrees with what episodes found)
- Heights below are TCP heights above the arm-base plane (the table top is within a few mm of it).
- Straight down at 2–9 cm: from the base line forward to ~0.5 m ahead of the base; sideways from 0.3 m
  outside its base to 0.4 m inward (~0.1 m past the midline between the arms).
- Straight down at ~19 cm: only to ~0.4 m ahead and to the midline. Higher is worse.
- Pitched approaches reach farther: 45° pitch reaches ~0.7 m ahead at 2–9 cm (`down_R(yaw, tilt)`,
  `grip_R`).
- Side grasps at 3–9 cm: a level approach heading forward fails ~0.2–0.3 m ahead of the base (pitch it
  down 20° and it works everywhere to 0.65 m ahead); a level approach heading toward the midline
  works from the base line to ~0.5 m ahead.
- So: the arm on an object's side picks it; things far forward need a pitched or side grasp;
  check with `dojo.reachable(side, p, R)` before committing (failures cost ~0.3 s wall each).

## Procedures
```python
from kinex import lib
D = lib.dojo
q = await D.joints("left")
r = await D.move_to("left", [x, y, z + 0.08], yaw=yaw)          # joint-space, fastest
r = await D.move_to("left", [x, y, z], line=True)               # straight line, keeps rotation
plan_l = D.plan_line("left", await D.joints("left"), p_l, R_l)  # plans are [(t, q)], no I/O
plan_r = D.plan_joint(await D.joints("right"), q_r, speed=0.8)
r = await D.execute({"left": plan_l, "right": plan_r})          # both arms at once, waits, verifies
plan = D.plan_tcp_path("right", q0, lambda t: (p_of(t), R_of(t)), T)   # moving goal / helix / turn
```
- `move_to(..., line=False)` interpolates joints: fast but the path is not straight. Near objects use
  `line=True` or `plan_line`. Chain plans with `D.concat`, add pauses with `D.hold`.
- Joint-space moves between two poses of equal height dip in between. Before a transit near tall
  objects or containers, or while something hangs below the gripper (`hang=` its depth), check
  `D.lowest(side, plan, region=(xmin, xmax, ymin, ymax))` over the object's footprint plus a margin; if
  the elbow, wrist or TCP dips below the object's top there, lift straight up first and transit high.
- `plan_line`/`plan_tcp_path` raise on a joint jump (posture flip) or unreachable sample: shorten the
  move, change yaw (±π/2 often helps), add tilt, or use a joint move.
- After a move that may touch something, compare `r["err"]` and the TCP (`await D.tcp(side)`) with the
  target: a stall means contact, not arrival.

## Timing that worked (sim seconds)
- Home → above a table object 1.2–1.4 s; 8 cm straight descent/lift 0.4–0.7 s; transfers of ~1.5 rad
  1.0–1.6 s; return home 1.0–2.2 s. `speed=` scales VMAX/AMAX; `D.CARRY_SPEED` for held objects.

## Open questions (report in your memo as `HYPOTHESIS <id>: <result> (<what was observed>)`)
- STOPS: the real stops of joints 1–3, joint4's upper and joint5's lower stop are unmeasured. If a stage
  leaves ≥0.5 s spare with nothing held, command one joint 0.3 rad past the IK range from a safe pose
  and read the joint back.
