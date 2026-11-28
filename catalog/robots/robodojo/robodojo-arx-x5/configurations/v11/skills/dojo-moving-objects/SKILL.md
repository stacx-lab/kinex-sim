---
name: dojo-moving-objects
description: Load when objects move on their own (conveyors). Grasping things that move on the RoboDojo station (conveyor belts) - measuring belt speed from head images, predicting positions, watching for new objects, matching by appearance, tracked grasps with dojo.plan_tcp_path, lifting and placing into a container held by the other arm.
---
# Moving objects (conveyor)

## Facts (two tasks, three episodes)
- The belt carries everything on it (objects and any container on it) at a constant speed along one world axis;
  measure it every episode: two head images a known sim time apart (wait 0.3–0.4 s; `fit_motion` needs ≥0.3 s), blob centroid
  projected on the belt-top plane at each time → `dojo.fit_motion([(t, xyz), ...])` gives the velocity
  and `at(t)`; refit with every later sighting.
- Height of a belt-borne object: `dojo.triangulate_blobs` of the same blob in the head and a wrist
  image at the same (frozen) time; reuse that height for every later head projection.
- Sim time is frozen while you look: images and planning cost nothing, so measure, plan the whole
  tracked trajectory, send it, and only then wait.
- Top-down reach limits where you can intercept: choose the grasp point inside the reach of the arm the
  object approaches (dojo-motion reach map); far forward needs a pitched or side grasp.

## Procedure: tracked grasp
```python
from kinex import lib
D = lib.dojo
track = D.fit_motion(sightings)                             # [(t, xyz)] from head images
x_of = lambda t_abs: track["at"](t_abs)[0]                  # belt along world x here; check yours
t1 = (await D.now())["t"]
T_pre = 1.2
q_pre = D.ik_down(side, [x_of(t1 + T_pre), y_obj, z_top + 0.10], yaw, await D.joints(side))
await D.grip(side, 0.9, wait_s=0.0)
await D.execute({side: D.plan_joint(await D.joints(side), q_pre, duration=T_pre)}, settle=0.0)
t2 = (await D.now())["t"]; q2 = await D.joints(side); R = D.fk(side, q2)[:3, :3]
def goal(t):                                             # descend over 0.7 s while following the belt
    s = min(1.0, t / 0.7); s = s * s * (3 - 2 * s)
    return [x_of(t2 + t), y_obj, z_top + 0.10 - (0.10 + grasp_depth) * s], R   # ends grasp_depth below the top
plan = D.plan_tcp_path(side, q2, goal, 1.5)   # send() is unchecked: D.keep_check({side: plan}) first
await D.send(side, plan)                       # keeps tracking 0.8 s after arriving
await D.wait(0.7); g = await D.grip(side, 0.0, wait_s=0.45)  # close on arrival while still tracking
```
- Check `g["held"][side]`, then lift a little (4 cm in 0.4 s) and check again before the big lift.
- Approach direction: top-down with fingers across the belt worked for a small rigid toy; a horizontal
  side grasp at the part's mid-height worked for a figurine; a basket handle bar was taken from the side
  pitched 20° down (a level approach hit the rim and shoved the basket 11–13 cm).
- A plush dog grasped from the side on the belt slipped on lifts above 5 cm (one episode), while plush
  dolls grasped top-down held through 16–18 cm lifts (5/5): grasp soft things top-down across their
  body when you can.

## Watching and matching
- Background difference of head images on the belt region (mask the grippers), components ≥ ~80 px,
  drop those predicted from known objects; then match the new object by colour components and by eye
  (crop + upscale) against the remembered or displayed reference. Look-alikes differ in one channel:
  compare all three.

## Placing into a held container
- Keep the container low and downstream while grasping; lift the object just above the rim; slide the
  container under the object (≤1 s); verify in the head image that the object is over the opening;
  open; retreat; then lift the container as required (the verifier fired during that lift).
