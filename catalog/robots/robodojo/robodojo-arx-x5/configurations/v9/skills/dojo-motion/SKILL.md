---
name: dojo-motion
description: Load before planning arm moves (reach, IK, keep-out boxes, straight or tilting paths). Moving the ARX X5 arms with kinex.lib.dojo - frames, TCP and gripper axes, bounded numpy IK and its flip option, reach and leaning, joint stops, speeds, staged plans (plan_joint, plan_line, plan_tcp_path) run by execute, keep-out boxes and clearance checks with held-object shapes, contact detection from joint lag and its limits.
---
# Arm motion on the RoboDojo station

## Robot facts (device profiles and URDF; verified in every recorded episode)
- World `world:base`: x to the robot's right, y forward (away from the robot), z up. Arm bases at the
  two robot-side (−y) corners of the table, rotated +90° about z (arm x = world +y). `D.base_T(side)` reads them.
- Home = all joints 0: TCP about 0.25 m in front of the base and 0.155 m above it, pointing forward.
  Joints 2 and 3 sit on their bounds there: straight lines (`plan_line`) from home fail (seen in 3
  tasks); leave home with `plan_joint` to a hover first.
- TCP = finger-pad centre, 0.15 m along flange x. Flange x = approach, flange y = finger-closing axis.
  `D.fk(side, q)` is the 4x4 TCP pose in world (columns: approach, closing axis, third).
- `D.down_R(yaw, tilt)`: pointing down, fingers closing along world heading yaw; `D.side_R(heading,
  pitch)`: side approach pitched down; `D.grip_R(approach, closing)`: anything else.
- `D.ik(side, p, R, seed)` returns joints for exactly R (flip=False). flip=True also tries R turned a
  half turn about the approach (same grasp for an EMPTY gripper; joint6 spans only ±3.14) and keeps the
  smaller joint travel. A flipped solution turned a held mug upside down and spun open fingers into a
  cup: never flip with something in hand. `move_to(yaw=)` flips only with an empty gripper; `ik_down`
  and `reachable` try the flip by default (pass flip=False while holding); `pick` flips (it opens
  first); read the rotation used back with `D.fk`.
- Joint range: the URDF's ±10 rad is not real. joint4 stops near −2.26; joint5 stops near ±1.55 (one
  arm stopped at +1.578 and threw a key; −2.06 and −3.02 targets stopped at −1.52 / −1.54). `D.ik` stays
  inside `D.Q_LO..Q_HI`; `D.send` refuses (ValueError) only targets beyond the measured stops (joint4 < −2.26,
  joint5 beyond ±1.578, joint6 beyond ±3.14), so keep hand-made joints inside `Q_LO..Q_HI`.
- A `far_posture` warning means the solution swings the arm through the workspace: a 3.8 rad joint
  swing it warned about knocked three standing tiles flat, and an unbounded branch dropped an object
  over the wrong basket. Never send such a move near standing objects without a keep-out check.
- Joints track within 1e-3 rad when free at VMAX 3 rad/s, AMAX 10 (speed=1); near 5 rad/s they lagged
  their plan by 0.18 rad. On
  contact the joints lag and the TCP stops short while the wait still says ok: `D.execute` reports the
  lag as `err` and ok=False above 0.012 rad (a collision showed 0.023 rad, a stall 1.7 cm short 0.029).
  Only fixed or heavy things show lag: a box shoved 15–18 cm read err ≤0.012 (ok True, 3/3) and
  knocked light objects show nothing — check them in a camera image after the move.

## Reach (kinematics + episodes)
- Reach is the horizontal distance from the arm's base origin (`D.base_T(side)[:3, 3]`), nearly the
  same in every heading: straight down at 2–3 cm above the table to ~0.45–0.50 m (0.48 m failed once);
  leaned 0.2 rad to ~0.55 m, 0.3 rad to ~0.575 m (more lean adds nothing); each ~2.5 cm shorter at 8 cm
  up; ~0.35 m at 18 cm up. A straight-up lift near the reach ceiling (TCP ~0.23 m above the table)
  fails: slide out along the part first (dojo-grasping).
- Pitched approaches reach farther: 45° pitch ~0.7 m ahead. At the edge of straight-down reach lean
  0.2–0.3 rad away from the base: `D.lean_R(side, p, yaw, tilt)` (worked in 4 tasks; one arm reached a
  coin 0.52 m away at 0.25 rad and did the whole task alone, where a relay had been planned); prefer a
  yaw at right angles to the base→target heading, otherwise the open fingertips sit at different
  heights (±13 mm at 0.3 rad). A leaned grasp holds the part tilted by the lean: account for it when
  the part's in-hand pose matters (a ring grasped leaned missed its hook). Side grasps: level works
  far out; near an
  arm's base they needed 30–35° pitch. Tilting the tool 0.15–0.3 rad rescued straight-down places at
  the edge of reach.
- Check every pose of a stage with `D.reachable` / `D.ik` before moving (a failed IK costs only wall
  time; every recorded refusal was right); check reach with leans 0–0.3 before planning a
  relay; the arm on an object's side picks it, cross-side jobs go through a relay (dojo-two-arms).

## Keep the arms off what you measured (collisions ended 23 episodes)
- Every recorded knock without the keep-out check (9/9) came from a move nobody checked (a look/park move, a
  re-square sweep, the second arm of a two-arm execute), a check whose box list missed the object, or a
  held part modelled as a point; 8 of 9 were joint-space swings of ≥1 rad. Routes that rose first,
  crossed above, then went straight down were clean 11/11. With objects registered, no registered
  object was knocked while the check was on (0 knocks in 10 episodes with the check on); contacts came
  only under allow=, after dropping a box, or with unregistered things (table, a band lying near a base).
- Register what must not be touched as soon as it is measured: `await D.keep_out(boxes={"row": (xmin,
  xmax, ymin, ymax, zmin, zmax), ...}, held={side: ((x0, x1), (y0, y1), (z0, z1))})` (held = the part's
  extent in the TCP frame: x along the approach, y the closing axis — a shape put on the wrong axis
  is mirrored after a wrist turn and let a held toothbrush turn a box 53°). A TURNED object: add its yaw
  as a 7th number (extents in its own frame about its centre); axis-aligned hulls of a turned cradle,
  laptop and rack caused false refusals in 4 episodes (~60 in one). Every later `D.execute` of the episode, in any
  program, refuses a plan whose links, gripper, wrist camera or held shape would come within the
  margin of a box (Euclidean distance), before sending.
- Reaching into a box on purpose (the object you grasp, the container you fill): `allow=("name",)` on
  `execute` (or `{side: names}` on `execute`/`keep_check` only) and on the shortcuts; allow only what
  you mean to touch. A tight fit:
  lower `keep_margin` (gripper, held shape) or `keep_link_margin` (links) on `execute`/`keep_check`. A
  plan that starts near a box may leave it but no new part may enter it. `await D.keep_check(plans)`
  dry-runs execute's check (zero sim time: plan every stage and every alternative this way first).
  Re-register a box after it moved; opening the gripper forgets its held shape.
- Margins: knocks passed ≤2.3 cm (held part, fingers) and ≤6.6 cm (links) from what they hit, so the
  defaults are 3 cm and 5 cm (0.07 links near rows of light standing objects); a part held by an end or
  off its centre: its full size plus ~2 cm of droop at the free end.
- `D.keep_check(plans)` is execute's keep-out check (the arm gap: `D.arms_gap`); `D.clear_of(side, plan, boxes, held=..., every=1)`
  checks boxes you have not registered (looser defaults) and returns `clear` (smallest distance to any
  box, from the link axes; negative = inside). The table is not a box: a low pitched pose put the wrist
  camera (6.5 cm behind the TCP, 5 cm along the TCP frame's third axis) into it once — keep the wrist
  camera ≥4 cm above the table.

## Procedures
```python
q = await D.joints("left")
plan_h = D.plan_joint(q, D.ik("left", p_hover, R, q))           # leave home with a joint move
r = await D.execute({"left": plan_h})
q = await D.joints("left")                                      # re-read before each new plan
plan_l = D.plan_line("left", q, p_l, R_l)                       # plans are [(t, q)], no I/O
plan_r = D.delay(D.plan_joint(await D.joints("right"), q_r), await D.joints("right"), 0.4)
r = await D.execute({"left": plan_l, "right": plan_r})          # both arms, waits, verifies
plan = D.plan_tcp_path("right", q0, lambda t: (p_of(t), R_of(t)), T)   # moving goal / helix / turn
```
- Every successful episode built its stages from `ik`/`lean_R` → `plan_joint`/`plan_line`/
  `plan_tcp_path` → `execute(plans, grips=...)`; `pick`/`place`/`transit`/`move_to` are shortcuts.
- Joint moves are fast but their path is not straight and dips between equal-height poses. Near
  objects use `plan_line`. `D.clear_of` checks the gripper, fingertips, arm links (every 3 cm, +3 cm
  for their radius) and held shape; `D.lowest` only the lowest TCP/wrist/elbow point.
- `plan_line` re-times itself when joints would turn fast and says so when it slows more than 2x:
  that usually means a wrist roll you did not intend. Plan errors name the joint that jumps.
- After a move that may touch something, compare `err` and the TCP with the target. Contact through a
  held tool shows no joint lag; a stall can also be the arm at its reach limit (no contact).

- Choose the finger branch (yaw or yaw+π: the same grasp, joint6 π apart) for the WHOLE pick → turn →
  place before moving: IK both through every pose, keep the one that solves everywhere with |joint6| ≤
  2.95 and the smaller roll, and aim later lines at the rotation from `D.fk(q)`, not `down_R(yaw)`
  (wrong branches cost a 3.9 s π roll, "joint6 jumps 3.13 rad", no IK halfway through a turn; 12 tasks).
- Lean the grasp and the release by the same rotation (held through the carry): the part is set down in
  the attitude it was picked in (4 tasks); leaning only one end tilts the part.
- Keep-out boxes do not include the table: check carries of a hanging part with `D.lowest(side, plan,
  hang=depth)` against the table and standing tops (+1–1.2 cm); rise 10–15 cm before a joint carry (a
  direct joint move from a grasp dipped a held charger below the table, caught offline).
- Poses near a stop stall short though IK accepts them (joint5 −1.52; a look pose 0.19 rad short on
  joint4): keep watcher and far poses within |joint5| ≤ 1.45 and take image poses from measured joints.

## Timing (sim seconds; more in dojo-playbook › Budget)
- Transfers of ~1.5 rad 1.0–1.6 s; return home 1.0–2.2 s. `speed=` scales VMAX/AMAX; `D.CARRY_SPEED`
  for held objects.

## Open questions (report as `HYPOTHESIS <id>: <result> (<observation>)`)
- STOPS: joints 1–3 stops and joint4's upper stop are unmeasured; joint4 = 2.29 was reached once.
