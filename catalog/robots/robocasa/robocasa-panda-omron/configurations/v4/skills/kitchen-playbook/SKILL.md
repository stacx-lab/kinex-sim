---
name: kitchen-playbook
description: Start here for any RoboCasa PandaOmron kitchen task - robot facts, sim-time rules, the kinex.lib.kitchen workflow (K.api lists every signature), when success fires (gesture, back-off, 0.3 m retreat), failure modes ranked by episodes lost, tooling traps and the end-of-task checklist.
---
# Kitchen playbook (PandaOmron in a MuJoCo kitchen)

## Robot facts (verified over many tasks)
- Load all 8 devices in one `devices` call (arm, gripper, torso, base, camera_left/right/wrist, world). Programs:
  `from kinex.lib import kitchen as K`; `finish(K.api())` lists every signature ("await" = async, e.g. `K.state()`).
- Frames: `base:base` (x forward, y left, floor z 0); arm base (0, 0, 0.7 + torso); TCP = flange * Rz(-90 deg) *
  (0, 0, 0.097), TCP z = approach, x = closing axis. Fingertips 1.3 cm past the TCP; hand box +-0.10 m along the closing
  axis, +-0.03 m across, 0.09 m deep; links 6-8 cm thick. Nothing below about 0.3 m is reachable: a floor item ends it.
- Gripper -1 open .. +1 closed, 0.5 s stroke, ~8 cm opening; joint_state is the COMMAND: verify with cameras. Sim time
  is the budget and only waits spend it: clouds, FK/IK, clearance and planning cost 0 s.
- IK: `K.ik` tries your seed, then `K.seeds_for`, raises on failure; `fallback=False` stays near it. Level hand at or
  below the arm base: flipped wrist; above the shoulder: pitch 25-30 deg down; try both signs `R @ diag(-1, -1, 1)`.

## Episode flow and time budget: measure and plan before motion
1. `info, ims = await K.look()`; `finish(info, file=ims)` (budget `max_s`). List each goal condition literally: fixture
   ("one cabinet ... the other" = two cabinets), count, relation (write down readings; pick what a person would check).
2. Survey at 0 s (kitchen-perception). Target, destination or route leg not in view: look NOW, empty-handed (joint-1
   swing, base still, ~4 s per side; or back 0.35 m + `K.scan_around`, 10-25 s). Searching while holding cost 10-25 s
   (5 tasks) and dropped items (2); targets behind the start pose were found late (3).
3. Plan offline: one park per group of subgoals, every posture (`K.reach_options`, `K.plan_arc`, `K.move_path(...,
   plan_only=True)`), base turns done empty-handed before the grasp. Unplanned first moves collided in six tasks.
4. Budget it: budgets 22.5-262.5 s; successes used a median 56 %, up to 92 %; failures ran out after 1-3 setbacks of
   10-50 s. Sum the clean costs, keep 10-20 s spare: wrist view 1-3 s; grasp 4-7; arm-only carry 2-5; place + back-off
   3-5; empty base leg distance / 0.5 m/s + 1, `K.carry_to` leg distance / 0.3 + 2; 90 deg turn 3-4.5; joint moves
   over 1.5 rad add 1-3 s; door open 15-21, close 6-17; drawer 7-17; knob 8-16; faucet 4-9. Over: one park, arm swings,
   fewer re-views. Wall: 61-66 min; own IK grids hit the 120 s exec timeout in seven tasks (`K.reach_options(max_s=)`).
5. One subgoal per exec, wrist re-measure after each. Placements first, the final gesture last; the last subgoal
   (carries too) inside `try/except K.EpisodeEnded`.

## When success fires (all goals are checked together, continuously)
- Gestures (doors, drawers, knobs, levers, faucets, rack push-in): mid-gesture, still in contact; doors must shut fully
  (sweep past closed). Appliance buttons: on the back-off (`K.press(back=0.22)`, kitchen-controls).
- Placements: anywhere from landing to ~0.3 m of hand travel - drops into jars, glasses, drawers and bowls at the
  release or 0.5-1.7 s later; plates, boards, counters at 0.07-0.30 m (racks pulled out: after release). Open, back off >= 0.3 m straight into free
  space (`K.retreat()`; under shelves or wall cabinets `K.retreat(up=0)` or straight `K.move_path` legs), wait 1 s.
- Multi-step tasks end the instant the final state holds: mid-carry (held jug under the stream, held bowl emptied over
  the basin), on contact while gripped, mid door push. Placements before a final gesture need no retreat (13 tasks).
- Not counted: items on a sink's wire dish rack for "in the sink" (2 tasks: map the basin z, release over open floor),
  items not adjacent or on the wrong counter. If 0.3 m + 1 s ended nothing, the state is wrong: re-measure, fix it.

## Failure modes, ranked by episodes they ended (23 of 102)
1. Item dropped or knocked out of reach (14): fast or unchecked carries (accel 0.4-0.5, vmax 0.5-0.7, no check between
   legs), fingertip, off-centre or tip grips, high or extended carries, releases near edges. `K.tuck`, `K.carry_to` /
   `K.carry_turn` with ref_px = `K.held_pixels()` after the lift; 'slipping' = stop, set down, regrip; place >= 0.2 m
   behind edges (kitchen-pick-place, kitchen-navigation).
2. Wedged or too-wide grip (2): a roll gripped with 2-4 mm margin per side would not leave the open hand; a full close
   wedged a soft item. Keep >= 0.75 cm per side (sections <= 6.5 cm), grip 0.6 on soft items, check the release (lift 5 cm, look).
3. Wrong gesture (2): a lever stalled after 3 cm and the right direction was dropped (12-13 cm at 0.04 m/s worked); a
   mixer dial turn fired only once the head was closed (head last). Command the full travel; check preconditions.
4. One each: arm hit a closed door reaching past it; item poured onto a dish rack; target found late, out of reach;
   grasp closed on air after a descent stopped > 8 mm high (= on the item: lift, re-measure); quit with 70 % of the
   budget left on an untested "deadlock" - test it (other direction, other door first); never stop with budget left.

## Contact and the soft arm
- Moves end 1-4.5 cm short under load (a full kettle 4-19 cm: short legs), 2-4 cm with `correct=0`. `K.move_tcp`:
  `max_err` 0.03-0.05 in free space, `max_jump=1.5` on joint moves (IK branch flips of 1.8-5.3 rad in seven tasks).
- "ok": false with correct=0 in free space = lag; constant TCP height, a "stall" line (`K.arm_to`, `K.arm_path`) or a
  base shove = contact: back off, re-plan (re-commanding grew a miss 5 -> 11 cm, repeated a jam 4 times). Shoves of
  up to 0.3 m: keep points in odom, convert with a fresh `K.odom()`.
- Wrist turns over ~90 deg at a via pose in free space (with translation they lagged 0.3-0.9 rad, jammed, dropped).
- Near fixtures `K.move_path(waypoints, P=P)` and `K.view_from_above(..., P=P)` with a torso cloud; keep P on (runs
  without it knocked items over, jammed); add synthetic points for unseen faces (a 2.4 cm planned clearance hit one).

## Reminders and checklist
- `finish(K.api())` or `K.api('carry')`, not kitchen.py (read hundreds of times); `[n for n in dir(K) if n.isupper()]`
  lists constants (home, limits, seeds). `K.drop_robot` returns Nx3 ((P, C) with C). Memos: `.kinex/memos/` (skills are read-only).
- `K.wait` raises `K.EpisodeEnded`; a K op line that never printed = the end came inside it: name that motion in the
  memo (five memos wrongly wrote "during the 1 s wait").
- Open (report as `HYPOTHESIS <id>: ...`): H5 button back-off distance (5 cm steps); H7 placement: hand distance
  or contact?; H8 did `K.carry_to` print 'slipping' before an item fell (held_px per leg)?
- Before you stop: no "task succeeded" message = not done: re-measure every goal and use the budget left. Then
  the hand >= 0.3 m from placed items, gripper open, a 1 s wait.
