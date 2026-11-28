---
name: dojo-grasping
description: Picking, holding, carrying, placing and handing over objects with the ARX X5 parallel grippers via kinex.lib.dojo (pick, place, grip, holding) - grasp height and yaw, the held check, low/thin and soft objects, carry speed, release without dragging, two-arm handover.
---
# Grasp, carry, place, hand over

## Gripper facts (verified across many episodes)
- Opening command 0..1 (`dojo.grip(side, value)`); 1 ≈ 8.8 cm between the pads, so objects wider than
  ~8.5 cm across the fingers cannot be grasped there.
- Closed on nothing it reads `dojo.GRIP_EMPTY` (0.185, the finger stop). Holding an object of width w it
  reads about 0.185 + w/0.108 (thin walls and bands read 0.21–0.29, a 3–4 cm part about 0.5).
  `held` = closed command and reading > GRIP_EMPTY + `dojo.HELD_MARGIN` (None when this program has not
  commanded that gripper: re-send the close first). A reading at 0.185 is EMPTY — misreading it as
  held caused a drop in a handover.
- Closing settles within 0.12–0.45 s (use 0.4 s); opening 0.3 s. The reading may drift down a little
  while carrying without losing the object; re-check before releasing.
- The fingertips reach only ~3 mm past the TCP (an arm commanded lower stalled on the table).

## Top-down pick (worked in 6 tasks; ~3.5 s sim for pick+lift)
```python
from kinex import lib
D = lib.dojo
await D.move_to("right", [x, y, z_top + 0.10], yaw=yaw)            # hover; then re-centre from the wrist
fp = await D.wrist_locate("right", lambda rgb: D.color_mask(rgb, hue), z_top)   # square=True for cubes
x, y = fp["center"][:2]
r = await D.pick("right", [x, y, z_grasp], yaw=fp["yaw"] + math.pi / 2)  # open, (above), down, close, check, lift
if not r["held"]:
    await D.grip("right", 1.0, wait_s=0.3)            # re-measure (wrist view) before retrying
```
- yaw: fingers close across the object's narrow dimension (`blob_on_plane(...)["yaw"]` is the long axis,
  so yaw = long-axis yaw + π/2). Squares/cubes: the long axis is meaningless; use
  `rect_on_plane(...)["yaw"]` (a side's heading; yaw or yaw + π/2 both close across two faces). Grasp at the centre of mass: off-centre grasps pivoted or slipped
  when the object was lifted, turned or carried.
- Height: TCP at the middle of the part you squeeze, never below table + 4 mm; for parts taller than
  ~3 cm, at least 1.5 cm below their top (open rims/walls: 1.2–1.4 cm below the rim held level, 1 cm
  pivoted). Thin flat parts (≤1.5 cm): TCP = table + 4–10 mm; 1.4 cm above the table missed a flat key.
- Open only as wide as needed (0.45–0.8) when neighbours are close; descend in a straight line.
- Hover 8–15 cm above and re-centre from the wrist image before descending on small parts
  (worked by hand in 4 tasks; `dojo.wrist_locate(side, mask_fn, z_top)` does it — stub-checked only,
  so look at the image it returns the first time).

## Side grasp (tall objects, cups, handles; objects too wide or too low for top-down)
```python
R = D.grip_R(approach=[0, 1, 0], closing=[1, 0, 0])      # level, heading forward, fingers horizontal
pre = p - 0.08 * R[:, 0]                                  # 8 cm back along the approach
q = D.ik("right", pre, R, await D.joints("right"), flip=False)   # check reach first (pitch 20° if not)
await D.grip("right", 1.0, wait_s=0.0)
await D.execute({"right": D.plan_joint(await D.joints("right"), q)})
await D.execute({"right": D.plan_line("right", await D.joints("right"), p, R)})   # straight in
g = await D.grip("right", 0.0)
```
- p: TCP at the object's centre line at a height that the pads can squeeze (≥1.5 cm below a rim).
  Lift straight up with `plan_line`; `dojo.place` keeps that rotation.

## Carry and place
- Carry at `dojo.CARRY_SPEED` (`dojo.place` does): a weakly held key dropped at 3.8 rad/s and survived
  at 1.4 rad/s; cars dropped in 1 s tilted transfers. Lift straight up first, transit high.
- Check `held` after lifting and on arrival (`place` reports `held_on_arrival`).
- Place: TCP target = support top + (grasp TCP height − object bottom), release a few mm above.
  `await D.place(side, [x, y, z_release])` descends straight, opens fully, retreats straight up.
- Release with opening 1.0 and retreat along −approach before any sideways move: a partial opening
  hooked a band and dragged the object off its hanger.
- Soft objects (plush) slipped on every lift over 5 cm: grasp deeper, lift little, or bring the
  container to the object instead.

## Hang a loop or band on a hook / cradle (worked 2 of 3 tries)
- Grasp the loop where it rests on the table (a known height), lift: it pivots about the pinch axis
  and hangs below the gripper. Carry it with a horizontal approach to ~10 cm in front of the hook.
- Measure the hanging part with the other arm's wrist camera parked as a watcher: the ray through its
  top meets the plane through the TCP normal to the approach (`dojo.pixel_ray` + `dojo.ray_plane`).
- Slide in until that top is over the hook, lower ~2 cm, open 1.0, retract along −approach, then up.

## Handover between the arms (worked once, failed twice)
1. Giver holds the object where the receiver can reach it pointing down (or tilted to the measured lean).
2. Re-measure the object in hand (two wrist rays → `dojo.triangulate`): it rotates in the giver's grip.
3. Receiver approaches 4 cm back along its own approach, then straight in; closes; **check its reading**.
4. Only then the giver opens (to ~0.45) and retreats along its approach; check the receiver still holds.
5. Receiver grasps at the object's centre — a grasp 8 mm off the centre dropped the key in the carry.

## When a grasp fails
- Closed empty: the target moved or the height/centre was off. Re-measure (wrist view), adjust height
  (lower toward table + 4 mm for low parts) or yaw by 90°, retry once; after two failures switch the
  grasp (other part of the object, other arm, side grasp `dojo.grip_R`, or tilt).
- Arm stalled before the target (`execute` ok False, joint lag): something is in the way — back off.

## Open questions (report as `HYPOTHESIS <id>: <result> (<observation>)`)
- SOFT: does a deeper grasp (TCP at the object's middle, fully closed) keep a soft object through a
  10 cm lift? Seen once: shallow side grasps slipped above 5 cm.
- FINGERTIP: the fingertips reach ~3 mm past the TCP (one stall measurement). A stalled descent
  (`pick(...)["descent_ok"]` False) next to a known table height measures it again.
