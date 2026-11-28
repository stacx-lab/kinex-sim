---
name: dojo-perception
description: Locating objects with RGB only on the RoboDojo station - head-camera colour blobs projected onto a known height plane, wrist-camera refinement, two-view triangulation, sizes and yaw from footprints, table height, occlusions and the pitfalls that misled earlier episodes.
---
# Locating things without depth

## Facts (verified in several episodes)
- Cameras: `head_camera` fixed above and behind the table looking forward-down (image right = world +x,
  image up = forward); `left_camera`/`right_camera` on the wrists, 30° off the approach axis. 640x480,
  pinhole, no distortion; intrinsics and mounts are in the profiles (`dojo.intrinsics`, `dojo.camera_T`).
- Reading an image costs no sim time. `img, rgb, Tc = await dojo.snapshot(cam)` returns the message (for
  `finish(file=...)`), the RGB array and the camera pose consistent with the arm joints at that moment.
- Head pixel → world on a horizontal plane (`dojo.pixel_to_plane`) is good to 3–10 mm **if the plane
  height is right**; 1 cm of height error moves the point ~8 mm along the viewing ray. Use the height of
  the face you see (an object's top), or the ground-contact pixel (`blob["bottom_uv"]`) at table height.
- Table height: in every episode that measured it, the table top was 0–5 mm above the arm-base height
  (`dojo.base_T("left")[2, 3]`). Refine by triangulating a table-level corner when mm matter.
- Wrist camera with the gripper pointing down: the TCP point projects near column 319.5, row ~300, but
  an object below the TCP appears higher in the image the farther below it is (12 cm below → row ~140),
  so never aim at a pixel: project the blob on the object's top plane (`dojo.wrist_locate` or
  `pixel_to_plane`). From 8–15 cm above that is good to ~1–2 mm — best for final alignment.
- Two-view triangulation (`dojo.triangulate([(o1, d1), (o2, d2)])`, rays from `dojo.pixel_ray`) of the
  same distinct point (corner, hole, tip) gave 0.03–6 mm ray gaps and gives heights; curved outlines
  are not the same point from two views (3–5 cm errors). Widely separated views condition it best.
- At home the grippers hide the bottom-left/right corners of the head image; raise the arms or mask them.
- Head footprints near the image edges are inflated 1.4–1.8x (side faces visible): do not rank or judge
  graspability by raw head blob width there; measure from a wrist view or fit a model.

## Procedure
```python
from kinex import lib
D = lib.dojo
img, rgb, Tc = await D.snapshot("head_camera")
mask = D.color_mask(rgb, (340, 20), s_min=0.4)        # hue range in degrees (wraps through 0)
found = D.blobs(mask, min_px=40)                        # largest first: n, uv, bbox, bottom_uv, px
if not found: raise RuntimeError("no red blob in head image")
top = D.blob_on_plane("head_camera", found[0], z_top, Tc)   # center, yaw, length, width on that plane
```
1. Segment by colour in HSV (`dojo.hsv`, `dojo.color_mask`). Grey table/robot pixels have low
   saturation; white objects: `dojo.white_mask`; pale colours: a low `s_min`. Join fragments split by
   highlights with `dojo.close_mask`. `dojo.blobs(mask, min_px, rgb=rgb)` adds each blob's mean colour
   (tell look-alikes apart on all three channels). Check a zoomed crop yourself when blobs are small.
2. Project to the right plane: object top for footprints (`blob_on_plane`; squares: `rect_on_plane`
   gives the side heading; thin stripes and straight edges: `line_on_plane`), table height for
   `bottom_uv`. Unknown height → triangulate from head + a wrist view (`dojo.triangulate_blobs` for a
   compact object, `dojo.triangulate` for a picked point). At home the wrist cameras only see the table
   ≥ ~0.3 m ahead of the arm base: move the arm so its wrist camera sees the object first (a hover
   10–15 cm above it is also the grasp approach).
3. Before closing on something small or thin, hover 8–15 cm above it, take the wrist image and
   re-centre (`dojo.wrist_locate`, or `pixel_to_plane` of the wrist blob at the top height). Re-measure after any contact: objects
   move when touched.
4. Moving scenes (a belt): difference two head images taken a known sim time apart (wait 0.2–0.4 s);
   skill dojo-moving-objects.
5. For judgements code cannot make (which object matches a picture or a description, digits on a
   board, which end is the front): `dojo.save_crop(rgb, blob["bbox"], "/tmp/x.png", scale=3)` and look at
   it (`finish(file=[path])`), or ask `kinex.subagent` with the crop and a constrained answer format;
   cross-check with colour statistics (`mean_rgb`) or a second view. Upscaled board crops identified
   the target in both episodes that needed it.

## Pitfalls that cost episodes
- Projecting a blob's centroid to the table plane when its visible face is higher (shifts it away
  from the camera) — use the top plane or the bottom pixel.
- Picking the wrong blob (shadows, the other gripper, similar colours): filter by size, region and shape;
  confirm with a second view.
- Trusting one head estimate for a thin/small part: refine with the wrist camera first.
