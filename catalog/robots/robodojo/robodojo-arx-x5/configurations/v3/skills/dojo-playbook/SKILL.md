---
name: dojo-playbook
description: Start here on the RoboDojo dual ARX X5 station (two 6-joint arms, parallel grippers, RGB head + wrist cameras, stepped Isaac Sim with a few seconds of sim time). How to run an episode with kinex.lib.dojo, budget sim time, verify each stage, finish (reset + open), and the failure modes that ended episodes.
---
# RoboDojo station playbook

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
  `peak_speed`; run: `execute` (both arms, timed `grips=`, arm-gap floor 6 cm), `move_joints`, `move_to`,
  `transit`, `send`, `wait`, `wait_still`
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
        # ... measure, plan (zero sim time), then move with D.execute / D.transit / D.pick / D.place ...
        finish({"state": state, "time": await D.now()}, file=imgs)
    except D.EpisodeEnded as e:            # "... the task succeeded" is the good case
        finish({"ended": str(e)})
    except (ValueError, RuntimeError) as e:  # IK/plan/guard refusals raise before their move
        finish({"error": str(e), "state": (await D.look(cams=()))[0]})

asyncio.run(main())
```

## Procedure
1. Load all 8 devices (world, head_camera, left/right arm, gripper, camera) with one `devices` call.
2. Look (`D.look()`); read the task text for objects, order, the success rule and the reset clause.
3. Measure with zero sim time (dojo-perception). Name things that need judgement (digits, categories,
   which end is the front, a symbol) from enlarged crops (`D.save_crop`), not from shape scores. When
   something else moves first (a demonstration, an opponent arm), stay still and use `D.wait_still`.
4. Plan offline: which arm reaches what (`D.reachable` for every pose of the stage, dojo-motion reach
   notes), the order, and the sim time each stage costs (print plan durations). Two arms: dojo-two-arms.
5. Execute one stage per exec. Check every DOJO line: `ok`, `err` (joint lag = contact), `held`; read
   the closed reading against the expected width; look at an image before closing, after lifting and
   after releasing.
6. Recover early: re-measure and retry once; after two failures of the same procedure change it
   (grasp point, yaw, pitch, arm, order).
7. Finish: open both grippers fully and `await D.reset()`; keep ≥2.5 s of sim time for it.
8. Memo `.kinex/memos/<task>.md`: procedures, relations, how to measure (no positions).

## Budget (sim seconds, measured)
- Home → above a table object 1.0–1.4 s; 8 cm straight descent/lift 0.3–0.7 s; close 0.45 s; open
  0.3 s; reset 1.9–2.5 s. A pick-and-place 3.5–5 s; both arms in parallel halve a sequence.
- Wrist half-turns are time sinks (a π roll planned at 3.9 s): keep the wrist roll the same from grasp
  to release; `D.yaw_of(R, fold=False)` gives the exact heading of a pose.

## Failure modes, ranked by episodes they ended (all tasks so far)
1. Grasp closed empty or the held object slipped / dropped (22): edge or corner pinches, grasps off the
   centre of mass, out-of-band readings carried anyway (worst in handovers), fast wrist swings while
   holding. → the grip reading decides (dojo-grasping): `D.grip(side, 0.0, expect=width)` arms a gate
   that stops moves with an out-of-band grip; read it before every lift, carry and handover release;
   turn the wrist before lifting or slowly; staged carries.
2. Collision (16): a held object, open fingers or the gripper housing hit a lid, flap, box wall, rack,
   rim or a just-released part; an upper arm swept a box; the arms hit each other (also an idle arm
   parked in the carry path). → rise first, turn in free space, `D.transit`/`D.clear_of` against measured
   obstacle boxes, one arm per shared area, park the idle arm away (dojo-two-arms).
3. Pushes lost, tipped or displaced objects (6): long strokes, a pusher wider than the gap between
   neighbours, a push sent with the gripper left open. → dojo-pushing; prefer pick-and-place.
4. Placement (5): released too high, a spot too narrow for the object, a released loop dragged. → release
   low and sized; open fully; retreat along −approach.
5. Button presses counted wrongly (3) → `D.press` (constant slow speed from 22 mm above; never probe).
6. Waiting on another agent too long (1): an "opponent done" check against an old reference image.
   → `D.wait_still` (frame-to-frame stillness).

## Before you stop
- Unless a wait reported "the task succeeded", it has not. With time left, check every clause of the
  task text (orientation, all objects, inside, upright, aligned), fix what is off, reset again.
