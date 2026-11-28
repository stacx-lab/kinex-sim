---
name: dojo-playbook
description: Start here on the RoboDojo dual ARX X5 station (two 6-joint arms, parallel grippers, RGB head + wrist cameras, stepped Isaac Sim with a few seconds of sim time). How to run an episode with kinex.lib.dojo, budget sim time, verify each stage, finish (reset + open), and the failure modes that ended episodes.
---
# RoboDojo station playbook

Load the skill for the step before doing it (they hold the procedures and the failure counts):
measuring → dojo-perception; any grasp, carry, release, hang or handover → dojo-grasping; arm motion,
reach, keep-out boxes → dojo-motion; both arms at once or another agent moving → dojo-two-arms;
pushing, sliding, lids, buttons → dojo-pushing; insertions, turning, screwing → dojo-wrist-turn;
pouring → dojo-pouring; conveyors → dojo-moving-objects.

## How this station works (verified over many episodes)
- Sim time is the binding budget (8–76 s per task); wall time (≈60 min) never ran out. Reading cameras,
  joint states, IK and planning cost **no** sim time: think, measure and plan offline, then move.
- Only `wait` advances time (rounded up to 0.04 s steps). A trajectory starts on receipt and replaces
  the active one. Both arms run in parallel under one wait.
- No depth camera. Positions come from head-camera pixels on a known height plane, refined by wrist
  views or two-camera triangulation (dojo-perception).
- Grasping is friction only. The gripper reading tells whether something keeps the fingers apart
  (`dojo.GRIP_EMPTY` = closed on nothing); compare it with `dojo.reading_for(width)`.
- Partial completion never ended an episode (3 of 4 objects packed, 2 of 3 stages done, plus a reset:
  still running at the limit). Do every clause of the task text.
- The verifier ends the episode the moment the task holds; tasks that ask to "reset" were accepted
  during the final move home with grippers open. `dojo.wait` then raises `dojo.EpisodeEnded`.

## The package `kinex.lib.dojo` (`from kinex import lib; D = lib.dojo`; docstrings via the lib tool)
- state: `look`, `joints`, `opening`, `holding`, `tcp`, `now`; poses: `fk`, `down_R`, `lean_R`, `side_R`,
  `grip_R`, `yaw_of`, `rot`, `base_T`; gripper: `grip`, `held_width`, `reading_for`
- IK: `ik` (flip=False default), `ik_down`, `reachable`, `look_at`; plans [(t, q)]: `plan_joint`, `plan_line`,
  `plan_tcp_path`, `plan_tilt`, `concat`, `hold`, `delay`; checks: `lowest`, `clear_of`, `arms_gap`,
  `peak_speed`, `keep_out` (registered boxes and held shapes every execute checks), `keep_check` (dry
  run of that check); run: `execute` (both
  arms, timed `grips=`, arm-gap floor 6 cm, keep-out boxes), `move_joints`, `move_to`, `transit`, `send`,
  `wait`, `wait_still`
- cameras: `snapshot`, `camera_T`, `pixel_ray`, `pixel_to_plane`, `plane_points`, `ray_plane`, `project`,
  `triangulate`, `triangulate_blobs`, `hsv`, `color_mask`, `white_mask`, `close_mask`, `blobs`, `top_face`,
  `blob_on_plane`, `rect_on_plane`, `line_on_plane`, `circle_fit`, `wrist_locate`, `fit_motion`, `save_crop`
- primitives: `pick`, `place`, `push`, `press`, `reset`. Errors: `EpisodeEnded`, `Refused`.

## Program skeleton (one stage per exec; `exec {python: ...}` or a file in .kinex/programs/)
```python
import asyncio, math
import numpy as np
from kinex import finish, lib
D = lib.dojo

async def main():
    try:
        state, imgs = await D.look()
        # ... measure, plan (zero sim time): D.ik / D.lean_R -> D.plan_joint / D.plan_line -> D.execute ...
        finish({"state": state, "time": await D.now()}, file=imgs)
    except D.EpisodeEnded as e:            # "... the task succeeded" is the good case
        finish({"ended": str(e)})
    except (ValueError, RuntimeError) as e:  # IK/plan/guard refusals raise before their move
        finish({"error": str(e), "state": (await D.look(cams=()))[0]})

asyncio.run(main())
```

## Procedure
1. Load all 8 devices (world, head_camera, left/right arm, gripper, camera) with one `devices` call.
2. Look (`D.look()`); read the task text for objects, order, the success rule and the reset clause. The
   verifier checks the end state the rubric names, not the method in the title (a "sweep" task passed by
   picking the cubes into the pan; 3 tasks): obey explicit prohibitions, otherwise use the most reliable
   method that reaches that state.
3. Measure with zero sim time (dojo-perception). Name things that need judgement (digits, categories,
   which end is the front, a symbol) from enlarged crops (`D.save_crop`), not from shape scores. When
   something else moves first (a demonstration, an opponent arm), stay still and use `D.wait_still`.
4. Plan the whole episode offline before the first motion: each stage from the previous stage's PLANNED
   end joints, through `D.keep_check` and `D.arms_gap`, over the open choices (arm, grasp branch,
   approach, heading); run only a combination that plans end to end (8 tasks; found too late, a missing
   reach forced an unplanned relay). Leave the hardest-to-grasp object and anything already in order
   where it is and build around it. Print the sim time each stage costs. Two arms: dojo-two-arms.
   Each exec has a wall-time limit: try candidates in order of likelihood and stop at the first that
   plans (IK grids and grid-search fits timed out whole execs; a failed `D.ik` costs 0.3–1 s).
5. Register what must not be touched (`D.keep_out`, dojo-motion) once measured. Execute one stage per
   exec. Check every DOJO line: `ok`, `err` (joint lag = contact with fixed or heavy things only),
   `held`; read the closed reading against the expected width; look at an image before closing, after
   lifting, after releasing and after any move near light objects (a knocked or pushed one shows no lag).
6. Recover early: re-measure and retry once; after two failures of the same procedure change it
   (grasp point, yaw, pitch, arm, order).
7. Finish: open both grippers fully and `await D.reset()` (registered keep-out boxes near the way home
   refuse it: `D.reset(allow=(names,))` or drop them first); keep ≥3 s of sim time for it.
   Task programs in .kinex/programs/: dry-run them a stage at a time; their automatic measurements and
   checks broke at the first real image in 5 of 7 tasks — then do that step by hand (pixels by eye +
   `D.triangulate`) and keep their plans.
8. Memo `.kinex/memos/<task>.md`: procedures, relations, how to measure (no positions).

## Budget (sim seconds, measured)
- Home → above a table object 1.0–1.4 s; 8 cm straight descent/lift 0.3–0.7 s; close 0.45 s; open
  0.3 s; reset 1.9–2.9 s. A pick-and-place 3.5–5 s; both arms in parallel halve a sequence.
- Wrist half-turns are time sinks (a π roll planned at 3.9 s): keep the wrist roll the same from grasp
  to release; `D.yaw_of(R, fold=False)` gives the exact heading of a pose.

## Failure modes, ranked by episodes they ended (141 recorded episodes)
1. Grasp closed empty or the held object slipped / dropped (31): edge or corner pinches, contacts
   below a part's mid-thickness, grasps off the centre of mass, low carries across walls, out-of-band
   readings carried anyway (worst in handovers), fast wrist turns while holding. → the grip reading decides (dojo-grasping):
   `D.grip(side, 0.0, expect=width)`; a low reading = wrong contact height; read it before every lift,
   carry and handover release; turn the wrist before lifting or slowly; staged carries.
2. Collision (23; with the `D.keep_out` check on, 0 knocks of registered objects in 10 episodes): unchecked joint swings of look, park and
   transport moves, a second arm's unchecked move, held parts modelled as points, an upper arm sweeping
   a box. → rise, cross above, go straight down; `D.keep_out` boxes (yawed for turned objects) plus the
   held shape (dojo-motion); one arm per shared area, park the idle arm away (dojo-two-arms).
3. Pushes lost, tipped or displaced objects (11): long strokes, a pusher wider than the gap, an open
   gripper, side pushes of a free flat object, a friction drag longer than needed. → dojo-pushing.
4. Placement (10) and releases that dragged the part out (3): released too high, lowered or released
   blind into an unmeasured slot (wedged above its base, fell flat), a tool propped on one end judged "in" by eye, a hang released without looking, a reset without
   checking seating, straight lifts after releasing into a holder. → release low and sized; look before
   opening; open fully; back out along −approach; check every placed part from two views before the reset.
5. A complete-looking final state refused for a condition never measured (4), button presses counted
   wrongly (3), wrong measurements (3), the wrong object chosen under the task's rule (2) → `D.press`; accept a fit only within its error bound; re-read the rule's wording and check
   the choice in a crop before acting.

## Before you stop
- Unless a wait reported "the task succeeded", it has not. With time left, check every clause of the
  task text (orientation, all objects, inside, upright, aligned), fix what is off, reset again.
- Before the final reset (it ends most episodes that will succeed): look (0 sim s) and fix gross faults
  (fallen, outside, a container moved: one rescue saved an episode); measure seating, level or lid
  closure where the rubric demands them (refused in 7 episodes of two tasks when never measured); do not
  spend sim time on small defects you cannot measure — the reset (1.9–2.9 s) is the test.
- Check `date -u` against the episode start before giving up (two workers stopped believing a few
  minutes were left when ~50 were), and never stop with sim time left: one stopped with 16 s unused.
- When a full, clean run is still refused, change one choice the task's rule leaves open (which item,
  which side, which orientation) rather than repeating it (one task: 8 identical runs refused, the other
  open choice accepted 1/1).
