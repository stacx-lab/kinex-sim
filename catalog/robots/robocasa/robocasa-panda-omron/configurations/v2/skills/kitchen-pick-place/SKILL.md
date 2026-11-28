---
name: kitchen-pick-place
description: Grasp, carry and place kitchen objects with the PandaOmron - top-down, rim-pinch and horizontal (shelf/fridge) grasps, carrying by arm swing or base, placing on, into or next to targets, verifying hold and release, retreating so success registers.
---
# Pick and place

## Facts (verified over several tasks)
- Physical grasping only: friction holds the object. Gripper opening is about 8 cm; wider items (bowls, cups, mugs)
  are pinched at the rim wall.
- Grasp at the object's centre height: closing 2-3 cm above centre slipped (two tasks); the hand often stops on the
  object a little high, so command about 1 cm below the measured centre for small round items.
- Re-measure from a close straight-on wrist view right before the grasp (stale estimates were 1-5 cm off and missed
  or shoved the object 10-13 cm).
- Success registers only after release AND the hand moving away (eight tasks): finish every placement with
  `K.retreat()`.
- Cups and bowls that landed tipped in a dishwasher rack were accepted; a tilted lid was not (kitchen-lids). Releasing
  from high above a stack let an item roll off.
- Before setting a held object down, measure how far it hangs below the TCP (its lowest points in the cloud) and
  descend to surface + hang + 1 cm.

## Procedures that worked
- Top-down grasp (small items on a counter/plate): hover 0.08-0.10 m above (`K.move_tcp(c + [0,0,0.1], K.rot_down(yaw))`,
  closing axis across the item's narrow side, e.g. `blob["major_xy"]` rotated 90 deg), re-measure, straight descent
  (`straight=True`) to centre height, `K.close_gripper()` (0.5-0.7 s), straight lift 0.08-0.15 m. Optional one-call
  version: `K.pick(center, R)` (checked offline only).
- Rim pinch (bowls/cups): rim circle from a wrist view 12-15 cm above; TCP = centre + (r_outer - 0.007) toward the
  shoulder, z = rim - 0.02..0.03, hand down, closing axis radial; close 0.6 s, lift 3-4 cm, check the rim rose.
  Under a shelf: tilt the approach 55-65 deg down, come in horizontally at rim height, descend only the last cm, keep
  the hand's top corner below the shelf (a pre-grasp backed off along the tilted axis rose into the shelf).
- Horizontal grasp from a shelf/cabinet/fridge (bottles by the neck, fruit): torso up as needed, approach pitched
  15-30 deg down, closing axis horizontal, pre-grasp 0.10-0.12 m back along the approach, line in to centre (+1 cm),
  close 0.6-0.8 s, lift 3-4 cm, retreat straight out past the shelf front before lowering. Reach the pre-grasp with
  `K.move_path([...,(pre, R)], P=P)` (it refuses paths within 2 cm of the opening, door bins or handles), then the
  last leg to the grasp without P.
- Curled/irregular items: aim at the thickest part (height map from a top view), fingers outside any hole.
- Carry: if the target is within arm reach, swing the arm with the base still (IK waypoints on an arc about the
  shoulder, hand level or the far side tipped up a few deg, `K.arm_path(qs, 3.0, minjerk=True)`, check
  `K.clearance` against cabinets and the faucet first). If the base must move: hold the object low and close,
  `K.drive_to(..., accel=0.3)`, and look at the wrist image after every segment (an unramped strafe+turn dropped a bowl).
- Place on a surface/tray/plate: hover 0.06-0.08 m above the measured target centre, straight down until the object
  is about 1 cm above the surface (the TCP stalls a few mm high once it rests - fine), open 0.4-0.5 s, `K.retreat()`.
  On a soft or uneven target (food stack), command slightly below its top, let the arm stall, `K.hold()`, then open.
  Optional: `K.place(target, R)` (checked offline only).
- Place into a bowl/sink/basin: release from about 0.1 m above the bowl rim (small food) or lower the carried bowl
  inside the basin until it is a few cm above the bottom; keep the hand's near end inside the opening.
- Place "next to" X: centre distance about r_X + r_object + 0.03 on the side away from other items (accepted twice).
- Into an oven/microwave: the target is the tray/plate surface, not the rack strip in front of it; measure it with
  the wrist camera after parking, release 0.06-0.08 m above its centre, closing axis parallel to the face.

## Skeleton (one subgoal per exec; adapt offsets to what you measured)
```python
import asyncio, numpy as np
from kinex import args, finish
from kinex.lib import kitchen as K
async def main():
    P, C = await K.scene_points()
    z = K.surface_z(P, args()["box"])                      # box around the support, from your look at the images
    objs = K.objects_on(P, C, z, args()["box"])
    o = objs[0]                                            # pick the one that matches the instruction (size, rgb)
    R = K.rot_down(np.arctan2(*o["major_xy"][::-1]) + np.pi / 2)   # close across the narrow side
    await K.open_gripper()
    await K.move_tcp(o["center"] + [0, 0, 0.10], R, max_err=0.05)
    # (re-measure here from the wrist view, then descend)
    await K.move_tcp([o["center"][0], o["center"][1], (z + o["top"]) / 2], R, straight=True)
    await K.close_gripper()
    tcp, _ = await K.move_tcp(o["center"] + [0, 0, 0.12], R, straight=True)
    P2, _ = await K.scene_points()
    finish({"left_support": K.points_near(P2, o["center"], 0.03, zmin=z + 0.01) < 10, "tcp": tcp})
asyncio.run(main())
```

## Failure modes
- (ended 1 episode) held bowl shaken loose by abrupt base motion -> ramp, pinch deeper, or carry by arm.
- (ended 1 episode) released on the bare rack in front of the tray while parked beyond reach of the tray.
- (cost 51 s once) item hooked on a finger after release: check the wrist image after every release.
- (cost seconds, 3 tasks) grasp from a stale or oblique estimate: re-measure up close first.
