---
name: dojo-grasping
description: Picking, holding, carrying, placing, hanging and handing over objects with the ARX X5 parallel grippers via kinex.lib.dojo (pick, place, transit, grip, side_R, reading_for) - grasp height, yaw and pitch, the held check, heavy and low objects, carry rules that avoid drops and collisions, release without dragging.
---
# Grasp, carry, place, hang, hand over

## Gripper facts (verified across many episodes)
- Opening command 0..1 (`D.grip(side, value)`); 1 ≈ 8.8 cm between the pads (objects wider than
  ~8.5 cm cannot be grasped across). Closed on nothing it reads `D.GRIP_EMPTY` (0.185). Holding width
  w it reads `D.reading_for(w)` = 0.185 + w/0.108 (it under-read a 2 cm stem by ~5 mm once);
  `D.held_width(reading)` inverts it.
- `held` = closed command and a reading clearly above 0.185. It says something keeps the fingers
  apart, not that the object is between them: fingers jammed on an edge read 0.89–0.98 with nothing
  held, a corner pinch read 0.305 and slipped. Judge a grasp by the reading against the expected width.
- Closing settles within 0.45 s; opening 0.3 s. `grip(..., wait_s=0)` only sends (held None).
  Gripper commands are remembered across the programs of an episode (`D.look()` loads them).
- The fingertips reach only ~3 mm past the TCP (a stall measurement; a TCP 7.5 mm above the table
  pushed without touching it).

## Top-down pick (worked in most tasks; ~3.5 s sim for pick + lift)
```python
await D.move_to(side, [x, y, z_top + 0.10], yaw=yaw)              # hover; then re-centre from the wrist
fp = await D.wrist_locate(side, lambda rgb: D.color_mask(rgb, hue), z_top)   # square=True for cubes
r = await D.pick(side, [*fp["center"][:2], z_grasp], yaw=fp["yaw"] + math.pi / 2)
ok = r["held"] and abs(r["opening"] - D.reading_for(width)) < 0.08
```
- Fingers close across the narrow dimension (`blob_on_plane` yaw is the long axis; squares: the side
  heading from `rect_on_plane`). Grasp at the centre of mass: heavy-headed tools pinched near the head
  pivoted or slipped (3/3); a hammer pinched at its volume centroid on the grip held 2/2.
- Height: TCP at the middle of the squeezed part, never below table + 4 mm; parts taller than ~3 cm at
  least 1.5 cm below their top; open rims 1.2–1.4 cm below the rim. Thin flat parts: table + 4–10 mm.
- Open only as wide as needed (0.5–0.8) near neighbours; a wide opening stalled on a neighbour.
- Never grasp from a head-only estimate when the part is small: hover and re-centre (head estimates
  were 1–3.5 cm off; wrist re-centred grasps closed 5/5).

## Side grasp (cups, bottles, mugs, tall or round objects)
- `R = D.side_R(heading, pitch)`; pre-grasp 8–9 cm back along R[:,0], open, straight line in (0.6 s),
  close. Use `D.ik(..., flip=False)` for every pose: a flipped pre-grasp spun the open fingers into the
  cup. Level approaches reach far out; near the base pitch 30–35°.
- Bottles: grasp the neck level from the side; containers: the body at mid-height or below the rim.

## Carry
- Lift 3 cm, re-read: carry only if the reading is in the expected band (eggs: readings that dropped
  below the band were lost 3/3, in-band ones arrived 4/4). Re-read on arrival before opening.
- Rise straight up above every obstacle first, turn the wrist only in free space, then cross and
  descend straight (`D.transit(side, p, clear_z=, hang=, boxes=)`). Every lid/flap/wall/board hit
  happened when a held object or the gripper turned or moved low next to the obstacle.
- Keep the wrist orientation constant from grasp to release when possible; fast carries with a wrist
  turn dropped a band and a bottle; ≥2 s carries with constant orientation held. `D.CARRY_SPEED` is the
  default in `place`/`transit`; firm neck grips survived 2+ rad/s.
- Heavy or long tools: minimise time under load; lift only as high as needed; a pinch at a pivot or
  joint keeps the tool hanging (it pivots about the pinch axis); plan the place with that hang.

## Place and release
- Target TCP = support top + (grasp TCP height − object bottom) + 3–6 mm. `D.place(side, p, ...)`
  transits, descends, opens and retreats straight up. Stacking: measure the new top with the wrist
  before each layer; the gripper reading gives the block size.
- Open fully (1.0) unless a neighbour is within reach of the fingers (eggs: 0.85); never 0.6 on a loop.
- Retreat straight up (or along −approach) before any sideways move: a sideways retreat with open
  fingers dragged a just-released board off a tower.
- Drop into a container: release over the opening (side pose pitched ~10°, 13 cm above the table, or
  tilted 45° just inside the lip) — 8/8 drops landed.

## Hang on a hook, branch or cradle (mugs 3/3 in the solved run; headphones 2/3)
- Measure the hole or loop IN HAND with the other arm's wrist camera (triangulated with the head),
  fit how it sags and twists in the grip, then start with the hole 5 cm before the hook tip, aligned
  with the hook axis, slide in along it (≈10 cm in 1.0 s), check no joint lag and an unchanged reading,
  open (0.7–1.0) and back out along −approach. Never release when the slide stalled.

## Handover (mid-air 1/1, through the table 4/4)
- Through the table is simplest: the giver sets the object down upright at a spot both arms reach (near
  the midline, 0.15–0.18 m ahead of the bases), retreats 7 cm back + 3 cm up; the receiver waits ≥12 cm
  away, re-measures with its wrist camera and grasps.
- Mid-air: the giver presents the free end toward the receiver; receiver pre-grasp 8 cm back, straight
  in, close, check its reading; then the giver opens fully; then both retreat. Pass `min_gap=0` to
  `D.execute` for the final approach only.

## When a grasp fails
- Closed empty: re-measure from the wrist, adjust height or yaw by 90°, retry once; after two failures
  change the grasp (other part, other arm, side grasp, tilt). Slow drift of the reading under load
  ended in a drop twice (0.75 → 0.36 over 4 s): put the object down and regrasp nearer its centre.
- Arm stalled before the target (`ok` False, lag): something is in the way — back off and re-measure.
