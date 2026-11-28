---
name: kitchen-playbook
description: Start here for any RoboCasa PandaOmron kitchen task - robot facts, sim-time rules, the kinex.lib.kitchen workflow (K.api lists every signature), episode flow (empty-handed survey, closed fixtures in front first), time budgets, when success fires, the release rule (K.place_down), failure modes ranked by episodes lost with the fix step, goal-condition reasoning, package traps and the end-of-task checklist.
---
# Kitchen playbook (PandaOmron in a MuJoCo kitchen)
## Robot facts (verified over many tasks)
- Load all 8 devices in one `devices` call (arm, gripper, torso, base, camera_left/right/wrist, world). Programs:
  `from kinex.lib import kitchen as K`; `finish(K.api())` lists every signature ("await" = async, e.g. `K.state()`).
- Frames: `base:base` (x forward, y left, floor z 0); arm base (0, 0, 0.7 + torso); TCP = flange * Rz(-90 deg) *
  (0, 0, 0.097), TCP z = approach, x = closing axis. Fingertips 1.3 cm past the TCP; hand box +-0.10 m along the closing
  axis, +-0.03 m across, 0.09 m deep; links 6-8 cm thick. Nothing below about 0.3 m is reachable: a floor item ends it.
- Gripper -1 open .. +1 closed, 0.5 s stroke, ~8 cm opening; joint_state is the COMMAND: verify with cameras. Only waits
  spend sim time: clouds, FK/IK, clearance, planning cost 0 s. `K.ik` tries your seed, then `K.seeds_for`, raises on
  failure. Level hand below the arm base: flipped wrist; above the shoulder: pitch 25-30 down; try `R @ diag(-1,-1,1)`.
## Episode flow and time budget: survey and plan before any motion
1. `info, ims = await K.look()`; `finish(info, file=ims)` (budget `max_s`). Write each goal condition literally (fixture,
   count, relation; "one cabinet ... the other" = two) and which parts of the end state the text leaves open.
2. Survey at 0 s EMPTY-HANDED: joint-1 sweep (4-15 s) or back 0.35-0.45 m + ONE `K.scan_around` (half turn 8-10 s, full
   17-22 s), saved in that exec; searching while holding cost 10-25 s and drops (8 tasks). No reused routes, memo
   positions or sizes (5 tasks). Looks finished = something is elsewhere: scan fully at 0 s (else 2 lost; re-arranging 0/8).
3. Closed doors ahead and no item in view: open the unit in front FIRST; never let an opened door cover a closed handle
   (2 tasks); items at a French-door seam: open both doors and park between them (2 tasks).
4. Plan offline: one park per group of subgoals with the item <= 0.75 m from the arm base, every posture
   (`K.reach_options`, `K.plan_arc`, `K.move_path(..., plan_only=True)`), turns empty-handed, the closing gesture from
   a planned park (unplanned first moves collided in 6 tasks; unplanned door closes ended 2 episodes). Seen once: an
   out-of-reach tray slid by an arm-only line (base still) to a spot one park served for every placement saved driving.
5. One subgoal per exec + wrist re-measure; placements first, final gesture last inside try/except EpisodeEnded.
   Subgoals at locations unknown at t=0 FIRST (a cabinet never found lost one episode; known ones first then won). Time
   tight: the hard, long subgoal FIRST (2 tasks: a closed fridge door + far item; a bowl into the fridge before an easier
   cup: failed with it last, succeeded once first; seen once: a reversed "Then" order passed; a setting may go first).
- Budgets 22.5-360 s; successes used a median 65 % (max 96 %); failures came after 1-3 setbacks of 10-50 s. Sum clean
  costs (s) + 10-20 spare: survey 10-22; view 1-3; grasp 4-7; arm carry 2-5; place + back-off 3-5; knob 10-18; faucet
  4-9; base leg m/0.5+1; `K.carry_to` m/0.3+2; 90 deg turn ~3 empty, 4-6 carrying; joint move > 1.5 rad +1-3; door open
  15-21, close 6-17 (+ ~6 press); drawer 7-17; each goal variant 10-26. Over budget: one park, arm swings, fewer views.
- Wall 61-66 min (median use 21-25, max 51): read `date -u`. IKFailed('ik_budget') after 100 s IK/program: no IK grids.
## When success fires (all goals are checked together, continuously)
- Gestures (doors, drawers, knobs, levers, faucets, rack push-in): mid-gesture, in contact; doors shut fully. Buttons
  fire at the end of the stroke or on the back-off (`K.press`). Placements: through ~0.3 m of hand travel (to 1.7 s after
  release): land, `K.retreat()`, wait 1 s; no retreat before a final gesture (13 tasks); a sink's dish rack != in it (2).
  Keep the retreat: seen once, success fired only with the hand well clear (torso up + base backed off), not at 0.17 m.
## Release rule: open only on a confirmed landing (opening unsupported ended 16 episodes)
- Lower straight down to support + hang - 1 cm (hang = grasp TCP z - item bottom, measured at the grasp), hold, and
  open only if the stop is within ~1.5 cm of support + hang (`K.place_down(support_z, hang, P=P)` returns 'landed' |
  'short' | 'unreachable' (no IK) | 'no_support', gap). Targets below the support are normal: judge the stop, not ok:true.
- 'landed' is no support detector: it read 'landed' in free air (shelves starting behind a compartment frame, 3/3 in one
  task), on an empty hand, on a cavity lip and astride a cavity's lip step. With `P=` (a fresh robot-free cloud) no
  support at support_z = ('no_support', n), unmoved (seen once: correct); 'landed' with P kept the item (2 tasks).
- After 'short' (grip kept) LOOK - wrist/torso view, or the item's bottom vs the support in a fresh cloud: open only if
  it visibly stands on it (handle-held pitchers/mugs read 'short' 1.7-3.3 cm standing, grasp-time hang off: opening
  won, 3 cases; blind opens lost 2). Else, or on a "stall" line, ok:false, err_m > 1.5 cm on an insert: `K.hold()`, back
  out 5 cm, re-measure (shelf front by point density, rim vs floor), re-plan >= 5 cm past the front (enclosure: item
  centre >= ~10 cm in, kitchen-pick-place), bottom 3-5 cm above, edges cleared (2 fell off fronts); plates >= 5 cm in.
## Failure modes, ranked by episodes ended (169 of 370) - and the step that fixed them
1. Dropped / knocked out of reach 70: off-centre, high, end, neck or fingertip grips (kitchen-pick-place); loaded turns
   (zero for round or loosely held items, at most one quarter turn otherwise: kitchen-navigation); loaded joint moves
   over ~1 rad/s (an IK branch flip flung the item); `K.tuck(y=0)` slid items into handles (2); unrolled round items
   (`K.roll_for_carry`); carries above 0.3/0.2; flat retreat legs (3). After a release: look.
2. Gesture stalled or wrong 23: full travel; push a stall the same way deeper before switching (toaster-oven doors:
   fist press down + drag, kitchen-doors-drawers). 3. Arm/base hit fixtures 19: forced through refusals,
   open doors, narrow freezer mouths, an arm folded into the body at full torso, unseen lips (`K.slab`): re-park instead.
4. Goal misread/unknown 17. 5. Released unsupported 16. 6. Time 8. Late target 5, air 3, flat items 2.
## Goal conditions: every goal looks met and nothing ends
- 0.3 m + 1 s ended nothing = the state is wrong: re-measure; vary the cheapest never-varied variable (category, which
  item where, doors, arrangement, relation, upright; ~15 s): the answer in 4 tasks. Release the first candidate early
  (late ones left 9-29 s to vary, 5 episodes). Test a memo's "cannot", compartment or position (2-5 s) before trusting it.
- Relations are task-specific: "next to" passed at 0.20-0.25 m from a plate and at a 3 cm rim gap, yet failed beside a
  plate on the counter (3 episodes) and 2 cm beside a tray; seen once: "next to X" (X on a plate) = touching the plate
  rim on its support: after one variant fails, try the other. Never fires: test the most different end state first (6).
## Contact, the soft arm and package traps
- Moves end 1-4.5 cm short under load (kettle 4-19 cm), 2-4 cm at `correct=0`; `max_jump=1.5` on `K.move_tcp`/`K.pick`
  (IK flips 1.8-5.3 rad, 7 tasks; `K.ik` fallback flips drove `K.arm_to` into fridge bins, 2). A "stall" line, big lag,
  constant TCP height or a base shove = contact: hold, back off, re-plan; arm motion turns the base: fresh `K.odom()`.
- `od, st, px = await K.carry_to(...)` / `K.carry_turn(...)`: THREE values (2-value unpacking crashed in 42 tasks); yaw
  changes > 0.35 rad turn in place first, <= 95 deg per step; the drive timeout scales with the leg (4 tasks).
- `qs, cl = await K.move_path(..., P=P, plan_only=True)` is a TUPLE (`.get('ok')` crashed 2 tasks); an unreachable leg
  raises IKFailed (catch it), low clearance never raises: accept only cl >= min_clear (None without P; negative plans hit,
  2 tasks). `K.move_tcp` defaults to max_err=None: pass 0.03-0.05 in free space.
- `K.held_pixels` sees anything within ~16 cm: read it >= 0.2 m clear (near shelves/fridge faces: false 'slipping'/'held',
  3 tasks). Empty ~700-860, thin fingertip items too (ratio checks only): see the wrist. 'slipping' (< 75 %) = set down.
## Reminders and checklist
- `K.api('carry')`, not kitchen.py. A K op line that never printed = the end came inside it. Memos (`.kinex/memos/`) hold
  methods, not positions or sizes, and `HYPOTHESIS <id>:` lines: H5 = when a button fires (stroke end, or how far into
  the back-off, 5 cm steps); H9 = grip height on a tall item (fraction of its height) and whether it held;
  H10 = which never-tried goal variable you changed and whether success fired; H11 = the `K.place_down` gap and outcome.
- Before you stop: no "task succeeded" = not done (quitting with 20-70 % unused lost 3 tasks): re-measure, vary an
  untested goal variable, use the budget; then hand >= 0.3 m from placed items, gripper open, a 1 s wait.
