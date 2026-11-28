---
name: kitchen-playbook
description: Start here for any RoboCasa PandaOmron kitchen task - robot facts, sim-time rules, the kinex.lib.kitchen workflow (K.api lists every signature), episode flow (empty-handed survey, closed fixtures in front first), when success fires, failure modes ranked by episodes lost with the fix step, goal-condition reasoning, package traps and the end-of-task checklist.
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
## Episode flow and time budget: survey and plan before any motion
1. `info, ims = await K.look()`; `finish(info, file=ims)` (budget `max_s`). Write each goal condition literally (fixture,
   count, relation; "one cabinet ... the other" = two) and which parts of the end state the text leaves open.
2. Survey at 0 s EMPTY-HANDED: target, destination, route legs (joint-1 swing ~4 s per side, or back 0.35 m +
   `K.scan_around` 10-25 s; kitchen-perception, kitchen-navigation). Searching while holding cost 10-25 s and drops
   (7 tasks); appliance or mandated waits are free survey time (2 tasks). Layouts, fixture sides and compartments change
   between episodes: never drive a remembered route or reuse memo positions (4 tasks).
3. Item or container not in view and the start pose faces closed doors: open the closed unit in front FIRST (hunting for
   an already-open one cost 76 s and an episode; unopened neighbouring cabinets stayed untested in another task). Several
   closed candidates: rank them; open so an opened door never covers a still-closed handle (wrong door 35-54 s, 2 tasks).
4. Plan offline: one park per group of subgoals, every posture (`K.reach_options`, `K.plan_arc`, `K.move_path(...,
   plan_only=True)`), base turns empty-handed before the grasp. Unplanned first moves collided in six tasks.
5. One subgoal per exec + wrist re-measure; placements first, final gesture last inside `try/except K.EpisodeEnded`.
- Budgets 22.5-360 s; successes used a median 60 % (max 96 %); failures came after 1-3 setbacks of 10-50 s. Sum clean
  costs + 10-20 s spare: wrist view 1-3 s; grasp 4-7; arm-only carry 2-5; place + back-off 3-5; knob 8-16; faucet 4-9;
  empty base leg m/0.5 + 1; `K.carry_to` leg m/0.3 + 2; 90 deg turn 3-4.5; joint move > 1.5 rad +1-3; door open 15-21,
  close 6-17; drawer 7-17. Over budget: one park, arm swings, fewer re-views.
- Wall 61-66 min (median use 21): read it with `date -u` (memo estimates wrong in 11 tasks; one quit 19 min early).
  `K.ik` raises IKFailed('ik_budget') after 100 s of IK compute per program (execs die at 120 s; with a longer timeout set
  `K.IK_BUDGET_S = None`): no own IK grids.
## When success fires (all goals are checked together, continuously)
- Gestures (doors, drawers, knobs, levers, faucets, rack push-in): mid-gesture, in contact; doors must shut fully
  (sweep past closed). Appliance buttons: on the back-off (`K.press(back=0.22)`, kitchen-controls).
- Placements: anywhere from contact while still gripped through the release to ~0.3 m of hand travel (inside
  `K.retreat`); jars, glasses, drawers, bowls up to 1.7 s after release. Open, back off >= 0.3 m into free space
  (`K.retreat()`; under shelves `K.retreat(up=0)`), wait 1 s. Placements before a final gesture: no retreat (13 tasks).
- Multi-step tasks end the instant the final state holds (mid-carry: jug under the stream). Not counted: items on a
  sink's wire dish rack for "in the sink" (2 tasks), items not adjacent, the wrong counter.
## Goal conditions: every goal looks met and nothing ends
- 0.3 m + 1 s ended nothing = the state is wrong. Re-measure every goal; list state variables never varied across tests
  (item category, which item where, doors open/closed, arrangement, compactness, lift/tilt size); vary the cheapest
  untested one now (~15 s each): that was the answer in 4 tasks; 8 assignments never varying the same items all failed.
- Never carry "X cannot be done", "it is in compartment A" or a position from a memo untested (2-5 s test first): an
  untested "cannot be lifted" cost a whole episode, a remembered compartment was empty (2 tasks).
## Failure modes, ranked by episodes they ended (103 of 246) - and the step that fixed them
1. Dropped / knocked out of reach (47). 'slipping' came first in 2 of 66 drops: checks detect, grip and carry prevent
   (kitchen-pick-place). Half from the grip: off-centre (0.9-1.4 cm on small round items, a tall bottle at 24-27 % of its
   height), an end, a neck, a fingertip pinch, a descent that stopped high. Also: unrolled round items at pitch 30-60
   (`K.roll_for_carry`), carries above 0.3/0.2, turning while translating, sweeping open doors or jars, early release.
   Keep >= 0.75 cm per side (sections <= 6.5 cm; tighter wedged in the open hand); after a release lift 5 cm and look.
2. Gesture wrong or stalled short (14): full travel; a stall is resistance - push the same way deeper before switching.
3. Outside the clearance model (11): door bins, shelf lips, frames, `K.pick`'s pre-pose, joint moves shutting open doors:
   synthetic slabs, `K.pick(..., P=cloud)`. 4. Goal misread (10). 5. Late target 5, bad release 5, time 3, closed on air 2.
- Fix step (39 failed -> next succeeded pairs): name the decisive moment and the cheapest move that would have saved
  it, then do exactly that - now if budget allows (set down + regrip, re-measure, re-plan), else as the memo's top line.
## Contact and the soft arm
- Moves end 1-4.5 cm short under load (a full kettle 4-19 cm: short legs), 2-4 cm with `correct=0`; `max_jump=1.5` on
  joint moves (IK branch flips of 1.8-5.3 rad in seven tasks). Wrist turns > ~90 deg only at a via pose in free space.
- An unexpected "stall" line (arm_path-based moves, also at correct=0), `K.arm_to` ok:false with a big lag, constant TCP height or a base shove = contact: hold,
  back off, re-plan; never open there (items fell, 5 tasks); re-commanding grew a miss 5 -> 11 cm. Shoves up to 0.3 m:
  points in odom, convert with a fresh `K.odom()`. Near fixtures give `K.move_path` / `K.view_from_above` a torso cloud P.
## Package traps
- `od, st, px = await K.carry_to(...)` / `K.carry_turn(...)`: THREE values (2-value unpacking crashed in 42 tasks). A yaw
  change > 0.35 rad is turned in place first; still plan constant-heading routes, turns empty-handed.
- `K.held_pixels` counts anything within ~16 cm of the wrist camera: ref and checks >= 0.2 m clear of surfaces
  (in-cabinet 7577 vs 2135 out). Ref <= ~1500 = empty hand (~700-750): regrasp. One after-lift ref for every leg.
- `K.move_path(..., plan_only=True)` never raises on low clearance (IKFailed still): accept only ok:true / clearance >= min_clear (2 tasks ran plans at
  -0.016..-0.037 and hit). max_err=None: ok:false only past 5 cm - read err_m. `K.move_tcp` defaults to max_err=None
  (no miss raise; IKFailed still): pass 0.03-0.05 in free space. `K.drop_robot(..., streak=0)` measures an item under a hovering hand.
## Reminders and checklist
- `K.api('carry')`, not kitchen.py; `[n for n in dir(K) if n.isupper()]` lists constants; memos (`.kinex/memos/`) carry
  methods and `HYPOTHESIS <id>:` lines, not positions. A K op line that never printed = the end came inside that motion.
- Open (report as `HYPOTHESIS <id>:`): H5 button back-off distance (5 cm steps); H9 grip height on tall items as a
  fraction of their height, and whether it held; H10 when nothing ends, which untested part you changed and if it fired.
- Before you stop: no "task succeeded" = not done (quitting with 20-70 % unused lost 3 tasks): re-measure, vary an
  untested goal variable, use the budget; then hand >= 0.3 m from placed items, gripper open, a 1 s wait.
