---
name: kitchen-playbook
description: Start here for any RoboCasa PandaOmron kitchen task - robot facts, sim-time rules, the kinex.lib.kitchen workflow, failure modes ranked by episodes lost, and the end-of-task checklist.
---
# Kitchen playbook (PandaOmron in a MuJoCo kitchen)

## How the robot works (verified over several tasks)
- Load all 8 devices first in one `devices` call (`action: "load"`): arm, gripper, torso, base, camera_left,
  camera_right, camera_wrist, world. Then `exec` programs that `from kinex.lib import kitchen as K`.
- Frames: everything in `base:base` (chassis origin on the floor, x forward, y left). Arm base = (0, 0, 0.7 + torso).
  TCP = flange * Rz(-90 deg) * (0, 0, 0.097): TCP z = approach (fingers point along it), TCP x = finger-closing axis.
  `K.tcp_fk`, `K.ik`, `K.rot_down`, `K.rot_forward`, `K.rot_axes` use exactly this (it matched TF in every check).
- Sim time is the budget; only waits spend it. Camera reads, clouds, FK/IK, planning cost 0 s: measure and plan
  everything before the first motion, and between motions.
- The arm settles 1-4.5 cm short of targets under load and straight lines end 1-2.5 cm short; one or two rounds of
  "re-command target + measured error" fix it (built into `K.arm_to`/`K.move_tcp` via `correct=`). A joint error that
  stays the same after another wait means contact: change the path, do not push harder.
- Arm or base contact with fixtures shoves the base (seen up to 25 cm / 17 deg). Odometry tracks it: keep scene
  points in odom (`K.to_odom`) and convert with a fresh `K.odom()` before every reach (`K.to_base`).
- Gripper: -1 open .. +1 closed, 0.5 s full stroke, about 8 cm max opening. Its joint_state is the COMMAND, not the
  opening: verify holds and releases with the cameras (`K.points_near`, wrist image), never with the grip state.
- Base: normalized twist (1 = 1 m/s, 1.5 rad/s), stops 0.5 s after the last twist, dead zone: speed ~ |cmd| - 0.26.
  Use `K.drive_to` / `K.drive_by` (dead-zone compensated, stall-detecting). See kitchen-navigation.
- Builtin IK fails often with its 0.1 s budget; `K.ik` widens the budget, accepts near misses (5 mm, 0.03 rad),
  retries from seeds that solved hard reaches before (elbow-up facing the target, forward-down planar, flipped wrist,
  home) and checks every answer with FK. `K.planar_ik(pos, pitch)` solves forward-down pushes when all else fails.
  A forward-pointing level hand at or below arm-base height needs the flipped-wrist family (j5 near +-2.5); a level
  hand low and close to the robot is unreachable - tilt it 30-60 deg.

## Package map (`kinex.lib.kitchen as K`; `lib` tool shows each signature)
- see/measure: look, state, cloud, scene_points, pixel_point, surface_z, objects_on, color_mask, blob, near_edge,
  fit_circle, fit_plane, points_near, crop, drop_robot, topdown_png, scan_around, clearance, link_points
- arm: tcp_fk, ik, planar_ik, line_qs, rot_down, rot_forward, rot_axes, axis_rot, move_tcp, arm_to, arm_path, hold,
  torso_to, grip, open_gripper, close_gripper
- base: odom, drive_to, drive_path, drive_by, to_odom, to_base
- composites (offline-checked only; the written procedures in the skills are the tested path): pick, place, push,
  rotate_about, retreat, reset. All waits go through K.wait, which raises K.EpisodeEnded when the episode ends.

## Tooling traps (each cost calls in two or more trials)
- Images returned by `device`/`devices`/`finish(file=...)` are already attached; `read` on their paths fails (ENOENT).
- Offline analysis in bash: use the Kinex Python (`.kinex/python/.pixi/envs/default/bin/python3`, numpy/scipy/cv2/PIL);
  system python3 lacks numpy and PIL; matplotlib is absent everywhere.
- An uncaught exception (IKFailed, empty-mask statistics) aborts the program mid-sequence: plan all IK first, then move.
- Move the torso in its own step, not inside an arm move near shelves (a combined move drove the hand into a shelf).

## Sim-time costs seen in successful episodes (plan against the task's budget)
- grasp 3-6 s (hover, re-measure, descend, close, lift); place 2-7 s; door pull by handle 10-14 s; drawer or door
  push 3-6 s; base leg about distance/0.5 m/s + 1 s; 180 deg turn 4-6 s; failed tries and contact recoveries were
  the largest losses (10-50 s). Short budgets (20-40 s) leave room for about one retry.

## Workflow
1. `info, ims = await K.look()` and `finish(info, file=ims)`: see all cameras, joints, TCP, odom and time budget.
2. Survey with clouds (kitchen-perception). Identify every target in the images before committing; look-alike
   fixtures (fridge beside oven) and wrong surfaces (bare rack vs tray) cost episodes.
3. Plan the whole sequence offline (IK for every pose, `K.clearance(qs, P, torso, exclude_q=q)` near openings).
4. Execute one subgoal per exec; after each: re-measure (wrist camera close-up), compare with the plan, continue.
5. After the last release: `await K.retreat()` and wait about 1 s - in six tasks success registered only once the
   hand had moved well away from the objects (or the gripper had opened), not at the release itself.

## Failure modes, ranked by episodes they ended
1. (1 episode each) arm hitting an unseen part of an enclosed fixture while reaching in; releasing on the wrong
   surface / parking out of reach of the right one; a held object shaken loose by abrupt base motion; a fixture
   control moved the wrong way. Remedies: kitchen-pick-place, kitchen-doors-drawers, kitchen-controls.
2. Time sinks in successful episodes: stale object estimates (grasp misses, 1-5 cm off from far views), base turns
   next to counters (blocked for seconds), objects hooked on a finger after release, IK searches in one exec
   ("exec timed out" after 120 s stops every device - keep IK scans small).

## Open questions (cheap field experiments; report as `HYPOTHESIS <id>: ...` in the memo)
- H1: after the final release, wait 0.5 s BEFORE `K.retreat()`: did the episode end during the wait or only during
  the retreat?
- H2: when an `arm_to` line still shows lag after correction, which `worst_joint` and at what angle? (j6 targets
  near 3.0 rad stalled in two tasks, yet j6 reached 3.64 in a planar push posture in a third.)

## Before you stop
- The episode ends by itself on success; if `wait` has not said "episode ended ... task succeeded", it has not.
- Check each goal condition with a fresh cloud: object on/in the target, doors/drawers at their end stop.
- Hand away from everything (retreat), gripper open, then a 0.5-1 s wait to let the checker see the final state.
