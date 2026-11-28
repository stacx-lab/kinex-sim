---
name: dojo-playbook
description: Start here on the RoboDojo dual ARX X5 station (two 6-joint arms, parallel grippers, RGB head + wrist cameras, stepped Isaac Sim with a few seconds of sim time). How to run an episode with kinex.lib.dojo, budget sim time, verify each stage, finish (reset + open), and the failure modes that ended episodes.
---
# RoboDojo station playbook

## How this station works (verified over many episodes)
- Sim time is the binding budget (8–76 s per task); wall time (≈60 min) never ran out. Reading cameras,
  joint states, IK and planning cost **no** sim time: think, measure and plan offline, then move.
- Only `wait` advances time (rounded up to 0.04 s steps). Commands buffer; a trajectory starts on receipt
  and replaces the active one. Both arms run in parallel under one wait.
- No depth camera. Positions come from head-camera pixels projected on a known height plane, refined by
  wrist views or two-camera triangulation (skill dojo-perception).
- Grasping is friction only. The gripper reading tells whether something is between the fingers
  (`dojo.GRIP_EMPTY` = closed on nothing). Never treat a reading at GRIP_EMPTY as held.
- Partial completion never ended an episode (3 of 4 objects packed, or 2 of 3 stages done, plus a
  reset: still running at the limit). Do every clause of the task text.
- The verifier ends the episode the moment the task holds; tasks that ask to "reset / return to initial
  pose" were accepted while the arms were still moving home with grippers open.
- When the episode ends during a wait, `dojo.wait` raises `dojo.EpisodeEnded` with the reason
  ("... the task succeeded" is the good case). Catch it at the top of each program.

## The package `kinex.lib.dojo` (`from kinex import lib; D = lib.dojo`; docstrings via the lib tool)
- state: `look`, `joints`, `opening`, `tcp`, `now`; poses: `fk`, `down_R`, `grip_R`, `yaw_of`, `rot`, `base_T`
- IK: `ik`, `ik_down`, `reachable`; plans [(t, q)]: `plan_joint`, `plan_line`, `plan_tcp_path`, `concat`, `hold`,
  `lowest`, `peak_speed`; run: `execute`, `move_joints`, `move_to`, `send`, `wait`, `grip`, `holding`
- cameras: `snapshot`, `camera_T`, `pixel_ray`, `pixel_to_plane`, `plane_points`, `ray_plane`, `project`, `triangulate`,
  `triangulate_blobs`, `hsv`, `color_mask`, `white_mask`, `close_mask`, `blobs`, `blob_on_plane`, `rect_on_plane`,
  `line_on_plane`, `wrist_locate`, `fit_motion`, `save_crop`
- primitives: `pick`, `place`, `push`, `reset`. Errors: `EpisodeEnded`, `Refused`.

## Program skeleton (one stage per exec; `exec {python: ...}` or a file in .kinex/programs/)
```python
import asyncio, math
import numpy as np
from kinex import finish, lib
D = lib.dojo

async def main():
    try:
        state, imgs = await D.look()
        # ... measure, plan, then move with D.move_to / D.pick / D.place / D.execute ...
        finish({"state": state, "time": await D.now()}, file=imgs)
    except D.EpisodeEnded as e:            # "... the task succeeded" is the good case
        finish({"ended": str(e)})
    except (ValueError, RuntimeError) as e:  # IK/plan/guard failures: keep the log, arm stays put
        finish({"error": str(e), "state": (await D.look(cams=()))[0]})

asyncio.run(main())
```
Gripper commands are remembered per program: in a new program `held` is None until the gripper is
commanded again (`D.place` re-sends the close itself).

## Procedure
1. Load all 8 devices (world, head_camera, left/right arm, gripper, camera) with one `devices` call.
2. Look: an exec program calling `state, imgs = await dojo.look()` and `finish(state, file=imgs)`.
   Read the task text for colours, counts, the success rule and whether a reset is required.
3. Measure the scene with zero sim time (dojo-perception): `dojo.snapshot`, `dojo.color_mask`,
   `dojo.blobs`, `dojo.blob_on_plane`, `dojo.triangulate`. The arms at home hide the bottom corners
   of the head image; raise them (one ~1.3 s move) only if something is hidden there.
4. Plan offline: which arm reaches what (`dojo.reachable`, reach map in dojo-motion), the order of
   stages, and the sim time each costs. Check IK for every pose of a stage before sending anything.
5. Execute one stage per exec program (approach / grasp+check / carry / release ...). Each dojo move
   returns after it finished and prints `DOJO {...}`: check `ok`, `err` (joint lag = contact),
   `held`, and look at a wrist or head image at critical moments (before closing, after lifting,
   after releasing).
6. Recover early: a closed-empty grasp, a slipped object or a moved target is re-measured and retried
   at once; two failures of the same procedure → change the procedure (grasp point, yaw, height,
   arm, tilt), do not repeat it.
7. Finish: if the task asks for it, open both grippers fully and `await dojo.reset()` (lift, home).
   Keep ≥2.2 s of sim time for that (open 0.3 + lift 0.4 + home ~1.5).
8. Memo: write `.kinex/memos/<task>.md` with procedures, relations and how to measure (no positions).

## Budget rules of thumb (sim seconds, measured)
- Home → above a table object: 1.2–1.4 s. Straight 8 cm descent or lift: 0.4–0.7 s. Close: 0.4 s.
  Open: 0.3 s. Place pose → home: 1.0–2.2 s. A pick-and-place took 3.5–4.5 s with tuned timings;
  `D.pick` + `D.place` with default speeds take ~5–7 s (place carries at CARRY_SPEED). Check
  `(await D.now())["remaining"]` before each stage.
- Use both arms in parallel whenever their stages are independent (`dojo.execute({ "left": p1, "right": p2 })`).

## Failure modes, ranked by episodes they ended
1. Grasp failed or object dropped (5 of 10 failed episodes): closed on nothing on thin/low parts, an
   off-centre grasp that slipped during a fast carry, a soft object slipping on lift, a 0.185 reading
   misread as held. → dojo-grasping: grasp at the object's centre of mass, check `held` after closing
   AND after lifting, carry at `dojo.CARRY_SPEED`, never hand over without the receiver's reading.
2. Pushing knocked over / displaced an object (2): a tall object pushed far tipped; an over-long push
   slid a laptop off its riser. → dojo-pushing: short strokes, low contact, grasp tall things instead.
3. Arm link swept through an object during a joint-space transit (1). → lift first, transit high;
   `dojo.lowest(side, plan, region)` gives the lowest elbow/wrist/TCP point over an area before sending.
4. A joint target beyond the simulator's joint stops threw the held object (1). → plan with
   `dojo.ik` (bounded) and send with `dojo.send` (refuses targets beyond the stops).
5. A release with a partial opening hooked the object and dragged it off its support (1). → open 1.0
   and retreat along −approach before any sideways move.

## Before you stop
- The episode has not succeeded unless a wait reported "the task succeeded". If time remains, check
  the scene against every clause of the task text (orientation, all objects, upright, inside), fix
  what is off, then reset again.
- Report in one paragraph what was done and why it can or cannot still succeed.
