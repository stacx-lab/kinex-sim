---
name: kitchen-playbook
description: Start here for any RoboCasa PandaOmron kitchen task - robot facts, sim-time rules, the kinex.lib.kitchen workflow (K.api lists every signature), when success fires (gesture, back-off, 0.3 m retreat), failure modes ranked by episodes lost, tooling traps and the end-of-task checklist.
---
# Kitchen playbook (PandaOmron in a MuJoCo kitchen)

## How the robot works (verified over many tasks)
- Load all 8 devices in one `devices` call (`action: "load"`): arm, gripper, torso, base, camera_left, camera_right,
  camera_wrist, world. Programs use `from kinex.lib import kitchen as K`; `finish(K.api())` lists every function with
  its signature ("await" marks async ones: `K.state()`, `K.torso_h()` must be awaited) - do not read the source.
- Frames: everything in `base:base` (x forward, y left, floor at z 0). Arm base = (0, 0, 0.7 + torso). TCP = flange *
  Rz(-90 deg) * (0, 0, 0.097): TCP z = approach, TCP x = finger-closing axis. Fingertips about 1.3 cm beyond the TCP;
  hand body about 0.2 m wide along the closing axis; wrist links 6-8 cm thick; nothing below z 0.2-0.3 m is reachable.
- Sim time is the budget; only waits spend it. Camera reads, clouds, FK/IK and planning cost 0 s: plan every pose
  first (`K.plan_arc`, `K.move_path(..., plan_only=True)`, `K.reach_options`).
- The arm is soft: moves end 1-4.5 cm short under load, 2-4 cm with `correct=0`; j7 lagged 1-2 rad after big wrist
  turns. `K.arm_to`/`K.arm_path` wait while joints still close in, then correct; a correction that does not shrink
  the error stops and prints "stall" (contact). Do large wrist turns at a via pose, then move straight and slowly.
  Pass `max_err` (0.03-0.05) to free-space `K.move_tcp`; `K.move_path` raises when it ends > 5 cm off.
- `"ok": false` lines with correct=0 in free space are lag, not contact; with a constant TCP height or a stall line it
  is contact: back off and re-plan rather than correcting into it (corrections pushed into doors and jars).
- Contact can shove the base (up to 25 cm); odometry tracks it: keep points in odom and convert with a fresh `K.odom()`.
- Gripper -1 open .. +1 closed, 0.5 s stroke, about 8 cm opening; joint_state is the COMMAND: verify with cameras.
- IK: `K.ik` tries the caller's seed, then recorded postures (`K.seeds_for`), verifies with FK and prefers joint margin;
  `fallback=False` stays near the seed. Level hand at or below the arm base: flipped wrist (knobs, drawer bars) or
  elbow-up (dishwasher bar); handles above the shoulder: pitch 25-30 deg down. Try both closing-axis signs
  (`R @ diag(-1, -1, 1)`): margins differed 0.84 vs 0.10. `K.planar_ik` only for forward-down pushes.

## When success fires
- Doors, drawers, knobs, levers, faucets, rack push-in: during the motion, still in contact.
- Appliance buttons (microwave, coffee machine, blender): only as the hand backs away 0.03-0.2 m - `K.press(back=0.22)`.
- Placements: only once the open hand is 0.23-0.3 m from the item - `K.retreat()` (>= 0.3 m), wait 1 s (drops into a
  jar or drawer sometimes registered on landing). Tasks mixing doors and placements ended after the final withdrawal.
- `K.wait` (used by every K function) raises `K.EpisodeEnded`; catch it around the final gesture and its back-off.

## Workflow
1. `info, ims = await K.look()`; `finish(info, file=ims)`. Read the instruction literally: which fixture, how many,
   which category; "one cabinet ... the other" meant two separate cabinets (halves of one double cabinet failed).
2. Survey with clouds (kitchen-perception); find every target before committing; zoom with `K.crop_png`.
3. Park once where every point of the subtask reaches (kitchen-navigation); plan offline; near fixtures and standing
   objects move by straight segments `K.move_path(waypoints, P=P)` (torso-camera cloud; refuses < 2 cm).
4. One subgoal per exec; after each, re-measure with the wrist camera and compare with the plan.
Sim time in clean runs: press or knob 2-9 s; door 4-12 s; drawer 6-11 s; grasp 3-6 s; place 2-7 s; base leg about
distance / 0.5 m/s + 1 s. Drops, wrong targets and contact recoveries cost 10-50 s or the episode.

## Failure modes, ranked by episodes they ended (15 of 84)
1. Item knocked over or dropped out of reach (4): unramped base turns, a turn with the arm out, a joint-space retreat
   past a placed item, a swing to the carry pose. Constant-heading base moves, straight arm moves, hold checks.
2. Wrong target or category (4): halves of one cabinet for "two cabinets" (2), a double cabinet for "door", an
   unresolved utensil category. List interpretations, prefer separate fixtures of the named kind.
3. Gesture or depth (2), positioning for a fixture motion (2), contact while inserting (1), an item at the gripper's
   width (1), wrong receptacle surface (1).

## Tooling traps
- Shipped skills are read-only: notes go to `.kinex/memos/`, new skills under a new name.
- The simulator's source is not readable; files written inside `exec` are seen through `finish(file=[path])`
  (image messages or PNG paths from `K.topdown_png`, `K.face_png`, `K.crop_png`), not arrays.
- Large IK grids in one exec hit the 120 s timeout: `K.reach_options(max_s=...)` stops in time.
- `K.clearance`/`K.drop_robot` return tuples or arrays as their first docstring line says; boxes take any `K.box3` form.

## Open questions (report as `HYPOTHESIS <id>: ...` in the memo)
- H5: what back-off distance registers an appliance button (0.03 m sufficed for blenders, 0.11 m did not for a
  microwave)? Back off in 5 cm steps and report where the episode ended.
- H6: is a container drop (jar, drawer) independent of the hand distance? Report the hand distance at success.

## Before you stop
- If no `wait` has said "episode ended ... task succeeded", it has not: re-measure every goal condition with depth.
- Hand away (>= 0.3 m) from placed items, gripper open, a 1 s wait.
