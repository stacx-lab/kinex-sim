---
name: kitchen-playbook
description: Start here for any RoboCasa PandaOmron kitchen task - robot facts, sim-time rules, the kinex.lib.kitchen workflow, when success fires, failure modes ranked by episodes lost, tooling traps and the end-of-task checklist.
---
# Kitchen playbook (PandaOmron in a MuJoCo kitchen)

## How the robot works (verified over several tasks)
- Load all 8 devices in one `devices` call (`action: "load"`): arm, gripper, torso, base, camera_left, camera_right,
  camera_wrist, world. Programs use `from kinex.lib import kitchen as K`.
- Frames: everything in `base:base` (chassis origin on the floor, x forward, y left). Arm base = (0, 0, 0.7 + torso).
  TCP = flange * Rz(-90 deg) * (0, 0, 0.097): TCP z = approach, TCP x = finger-closing axis (matched TF in every
  check). Closed fingertips reach about 1.2-1.5 cm beyond the TCP.
- Sim time is the budget; only waits spend it. Camera reads, clouds, FK/IK and planning cost 0 s: measure and plan
  every pose before the first motion. Successful episodes that planned first used about a third of their budget.
- The arm is soft: moves end 1-4.5 cm short under load or contact, and with `correct=0` even in free space (2-4 cm).
  `K.arm_to`/`K.move_tcp` re-command target + error (`correct=`) and wait while a joint is still closing in (j7 lagged
  1-2 rad after big wrist turns in four tasks). A lag that stays after correction with the TCP > 3 cm off is contact:
  re-plan an unintended contact; for an intended one (a press, a push to a stop) command past the stop. Pass
  `max_err=0.03` to free-space `K.move_tcp` calls so a program stops at an unexpected stall instead of moving on.
- Contact can shove the base (up to 25 cm / 17 deg); odometry tracks it: keep points in odom (`K.to_odom`) and convert
  with a fresh `K.odom()` before every reach (`K.to_base`).
- Gripper -1 open .. +1 closed, 0.5 s stroke, about 8 cm opening; its joint_state is the COMMAND: verify holds and
  releases with the cameras (`K.points_near`, wrist image).
- Base: normalized twist (1 = 1 m/s, 1.5 rad/s), stops 0.5 s after the last twist, dead zone ~0.26: use `K.drive_to`.
- IK: `K.ik` tries the caller's seed, then postures that solved hard reaches (`K.seeds_for`), checks every answer
  with FK and prefers ones away from joint limits. Level hand at or below the arm base: the flipped-wrist family
  worked for knobs, drawer bars and a rack edge, the elbow-up family for a dishwasher bar (K.ik tries both); level
  hand high and close (< 0.6 m ahead, 0.3-0.4 m above the arm base): unreachable - pitch 30-45 deg down; handles above
  the shoulder: pitch 25-30 deg down with `free_axis=[0, 1, 0]`. `K.planar_ik(pos, pitch)` only for forward-down pushes.

## When success fires
- Fixture tasks (doors, drawers, knobs, presses, lids pushed shut): during the motion, while still in contact.
- Placements and lifted lids: only after the gripper opened AND the hand moved away (eight tasks; a hand hovering
  7-8 cm above a placed item did not trigger it): end with `K.retreat()`, then wait about 1 s.
- `K.wait` (used by every K function) raises `K.EpisodeEnded` with the reason; catch it around the final gesture.

## Package map (`finish(K.api())` lists every signature; `lib` tool path `kitchen.<name>` shows one)
- see: look, state, cloud, scene_points, drop_robot, pixel_point, surface_z, objects_on, color_mask, blob, near_edge,
  fit_circle, fit_plane, door_angle, surface_tilt, points_near, crop, box3, topdown_png, face_png, crop_png,
  view_from_above, scan_around, clearance, link_points
- arm: tcp_fk, ik, seeds_for, reach_options, planar_ik, line_qs, rot_down, rot_forward, rot_axes, axis_rot, move_tcp, arm_to,
  arm_path, move_path, hold, torso_to, grip, open_gripper, close_gripper, turn_wrist, press, rotate_about, retreat, reset
- base: odom, park_for, drive_to, drive_path, drive_by, orbit_about, to_odom, to_base
- optional, offline-checked only (the skills' written procedures are the tested path): pick, place, push

## Tooling traps (each cost calls in two or more trials)
- Shipped skills are read-only (edits fail EACCES): put notes in `.kinex/memos/`, new skills under a new name.
- The simulator's source is not readable; searching for it only costs time.
- Files written inside `exec` are not visible to bash or `read` (ENOENT); see images through `finish(file=[...])`,
  which takes image messages or PNG paths (`K.topdown_png`, `K.face_png`), not arrays.
- Bash analysis: `.kinex/python/.pixi/envs/default/bin/python3` (system python3 lacks numpy and PIL).
- An uncaught exception aborts a program mid-motion: solve all IK first, then move; `K.retreat` catches IKFailed.
- Boxes: `[[xmin,ymin,zmin],[xmax,ymax,zmax]]`, `[[xmin,ymin],[xmax,ymax]]` or `[xmin,xmax,ymin,ymax(,zmin,zmax)]`.

## Workflow
1. `info, ims = await K.look()`; `finish(info, file=ims)`. Read the instruction literally (which fixture, one or all).
2. Survey with clouds (kitchen-perception); identify every target in the images before committing.
3. Park (kitchen-navigation), then plan the whole sequence offline: IK for every pose; near openings, door edges
   and appliance tops move by straight segments `K.move_path(waypoints, P=P)`, which refuses paths closer than 2 cm.
4. One subgoal per exec; after each, re-measure with the wrist camera and compare with the plan.
5. Finish as "When success fires" says.
Sim time seen in clean runs: press or knob turn 2-9 s in all; door open or close 4-12 s; drawer 6-11 s; grasp 3-6 s;
place 2-7 s; base leg about distance / 0.5 m/s + 1 s. Wrong targets and contact recoveries cost 10-50 s.

## Failure modes, ranked by episodes they ended (7 of 37)
1. Wrong target (2): released on the bare rack instead of the tray; opened the double cabinet for "door".
2. Positioning for a fixture motion (2): reached into a fridge without a clearance check; parked too close to a door.
3. Gesture or depth (2): faucet lever moved the wrong way; kettle switch pressed at its edge, too shallow.
4. Transport (1): a rim-held bowl shaken loose by abrupt base motion.
Time sinks: stale far-view estimates, base turns next to counters, IK searches in one exec (exec timeout 120 s).

## Open questions (report as `HYPOTHESIS <id>: ...` in the memo)
- H3: does a single brisk sweep of about 30 deg shut a fridge door by momentum (a 52 deg sweep coasted shut)?
- H4: does a kettle's on-switch work with the lid open (it worked only after the lid latched)?

## Before you stop
- If no `wait` has said "episode ended ... task succeeded", it has not: re-measure every goal condition with depth.
- Hand away from placed items, gripper open, a 0.5-1 s wait.
