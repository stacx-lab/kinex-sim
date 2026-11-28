---
name: dojo-wrist-turn
description: Load before inserting a part into a hole or slot, turning a key or knob, or screwing. Inserting and turning with the ARX X5 wrist via kinex.lib.dojo - peg/tube/key/nut insertion from above with in-hand measurement by the other arm's camera, screwing (pitch-matched helix with regrasp cycles), turning a key or knob about a fixed axis with plan_tcp_path, and the joint6 range that limits each grip.
---
# Insertion, wrist turns, screwing

## Facts
- Pointing down, joint6 rolls the fingers about the vertical; joint6 − joint1 sets the finger yaw.
  Pointing down, positive joint6 turns the fingers clockwise seen from above (= a negative angle about
  world z; tightens a right-hand thread).
- joint6 spans ±3.14 rad: about one turn per grip; more needs regrasp cycles. Plan errors naming
  joint6 ("jumps ~3.1 rad") mean the requested roll runs past the stop: start the grip at the other
  end of the range or turn the other way.
- The TCP is 1.4 mm off the joint6 axis: turning about a fixed point needs IK at every step
  (`D.plan_tcp_path` keeps the TCP on the point while the rotation changes).
- Parts move in the grip: a lying tube grasped near its end tilted 0–17° during the swing upright; a
  key turned 25–48°. Always re-measure the part in hand before inserting.
- No force sensing: contact shows only as joint lag (`execute` err) or a changed gripper reading.

## Insert from above (tubes 3/3 in one solved episode, key 1/1, bread slices 2/2 with a side watcher)
1. Carry the part upright to 2–2.5 cm above the hole, turning it away from standing neighbours first
   (a direct joint carry swept a tube within 3 mm of a standing one), then one straight line in.
2. Measure the held part with the OTHER arm's wrist camera parked as a watcher 6–20 cm away
   (`D.look_at`; a holding arm's own camera is blocked by tall parts, but for flat holed pieces it saw
   the in-hand offset and 10 of 10 pieces seated): silhouette row centres below the fingers → axis and tip,
   rays cut with the holder's finger plane (<1.5 mm), or two wrist rays triangulated (<1 mm).
3. Correct tilt and offset by rotating about the measured tip and moving the tip over the hole
   (`D.plan_tcp_path`); check again (tilt <1°, offset ≤1.5 mm worked).
4. Lower straight down in 1–2 short steps, watching `err`; tubes released once ~2.5 cm inside fell and
   seated upright 5/5. Never open while the watcher shows the part above the plate; blind lowerings
   into a slot wedged a flat part 1.1 cm high and let another fall flat (3 episodes, one task). A flat
   part pinched at one edge pivots in the grip: rotating the hand to level it made the tilt worse
   (2.9° → 6.8°) — move it by translations only; pick its bottom corners in the watcher image (rays ∩
   its face plane), lower just below the slot's top, re-check, then lower to the floor. In or in front:
   its bottom hidden behind the near wall = in; its face covering the wall = in front (lift, shift away
   from the watcher, re-lower). Seated shows joint err < 0.003 rad at the end, but a descent in front
   of the slot read 0.0023 too — always check the occlusion. A part released in a slot about twice its
   thickness leaned 4–10° afterwards (2 episodes): image it right after the open, before homing.
5. Release, back out along −approach, and use that empty arm as the watcher for the other arm.

## Re-orient a lying part and plug it in (charger plug 1/1)
- Grasp across the part's width with the closing axis chosen so joint6 stays near 0, rise straight to
  ≥15 cm, turn it in the air so the plug face points down and its spacing axis lines up with the socket
  axis (one rotation applied to the grasp rotation), joint move to 2–3 cm above the socket (check
  `D.lowest(side, plan, hang=part_depth)`), then a straight line down at ~0.12 m/s; `err` < 0.012 = entered; open,
  back out along −approach, reset. Measure the socket from a watcher view along its axis.

## Turn about a fixed vertical axis (key, knob; also screwing)
```python
q0 = await D.joints("left")
T0 = D.fk("left", q0); p0, R0 = T0[:3, 3], T0[:3, :3]
ang, dz, T = -1.05, 0.0, 0.6            # rad about world z (negative = clockwise from above = tightening), m, s
plan = D.plan_tcp_path("left", q0, lambda t: (p0 + [0, 0, dz * t / T], D.rot("z", ang * t / T) @ R0), T)
r = await D.execute({"left": plan})
```
- Choose the grasp yaw so joint6 starts near the end of its range opposite to the turn.

## Screwing (three nuts on bolts, both arms in parallel, worked)
1. Grasp the nut top-down across two flats; carry it above the bolt.
2. Bolt axis from two wrist images at different joint6 angles (≈0.5 mm); head-only was 2–12 mm off.
3. Seat: straight down until the nut's bottom is a few mm below the measured bolt top; check level.
4. Cycle: turn forward to joint6's far end while descending about one thread pitch per turn → open
   to ~0.7 → turn back without descent → close → repeat to depth (≈3.9 s per cycle, both arms at once).
5. Release (1.0), lift straight up along the axis, reset.
