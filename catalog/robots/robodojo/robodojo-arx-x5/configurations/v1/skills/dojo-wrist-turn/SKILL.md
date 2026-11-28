---
name: dojo-wrist-turn
description: Turning and inserting with the ARX X5 wrist via kinex.lib.dojo.plan_tcp_path - screwing nuts or caps (pitch-matched helix with release/turn-back/regrasp cycles), turning a key or knob about a fixed axis, inserting a peg/key/nut from above, and the joint6 range that limits each grip.
---
# Wrist turns, screwing, insertion from above

## Facts
- Pointing down, joint6 rolls the fingers about the vertical; joint6 − joint1 sets the finger yaw.
  Positive joint6 turns clockwise seen from above (tightens a right-hand thread; checked by FK).
- joint6 spans ±3.14 rad: about one turn per grip. More turning needs regrasp cycles.
- The TCP is 1.4 mm off the joint6 axis, so turning about a fixed point needs IK at every step:
  `dojo.plan_tcp_path` keeps the TCP on the point while the rotation changes (IK seeded step to step).
- Joint6 at 5 rad/s tracked (≈6.2 rad in 1.6 s). There is no force feedback: contact shows only as
  joint lag in `dojo.execute`'s `err`.

## Turn about a fixed vertical axis (key, knob; also screwing)
```python
from kinex import lib
D = lib.dojo
q0 = await D.joints("left")
T0 = D.fk("left", q0); p0, R0 = T0[:3, 3], T0[:3, :3]
ang, dz, T = -1.05, 0.0, 0.6            # rad (negative = counter-clockwise from above), metres, seconds
plan = D.plan_tcp_path("left", q0, lambda t: (p0 + [0, 0, dz * t / T], D.rot("z", ang * t / T) @ R0), T)
r = await D.execute({"left": plan})
```
- Before a long turn, choose the grasp yaw so joint6 starts near the end of its range opposite to the
  turn (e.g. near −3.1 for a clockwise turn) — compute it offline with `dojo.ik_down` for both the
  grasp and the turn's start pose.

## Screwing (worked: three nuts on bolts, both arms in parallel)
1. Grasp the nut top-down across two flats; carry it above the bolt at bolt top + ~4 cm.
2. Locate the bolt axis precisely: wrist images from two different joint6 angles (e.g. 90° apart) while
   hovering; each gives the bolt's centre column → least-squares axis (≈0.5 mm). Head-only estimates
   were 2–12 mm off: too much for a nut.
3. Seat: TCP straight down until the nut's bottom is a few mm below the measured bolt top (the nut's
   bottom is measured from the grasp: grasp TCP height − table height); check the nut sits level.
4. Cycle: turn forward to joint6's far end while descending about one thread pitch per turn (a few mm;
   check the nut height in the wrist image after the first turn) → open to ~0.7 (clears the hex
   corners) → turn back with no descent → close → repeat until the required depth. ≈3.9 s per cycle;
   both arms' cycles in one execute.
5. Release (open 1.0), lift straight up along the axis, reset.

## Insert from above (worked: a key into a lock)
- Hover the tip 1–1.5 cm above the hole, rotated so the part's features match the slot; confirm in the
  wrist image that part and hole line up (same image column); lower in two short straight steps
  (≈0.5 s each) to the measured depth and watch `err` for resistance; then turn without withdrawing.
- Re-measure the part in the gripper (two wrist rays → `dojo.triangulate`) after any regrasp or
  reorientation: the part rotates in the grip (25–48° seen) and the insertion pose must use the measured
  pose, not the planned one.
