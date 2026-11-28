---
name: dojo-perception
description: Load before measuring where things are or what they are. Locating objects with RGB only on the RoboDojo station - head-camera colour blobs projected onto a known height plane, top faces of boxes, rims and round objects, wrist-camera refinement and watcher views, two-view triangulation, identification by enlarged crops, and the pitfalls that misled earlier episodes.
---
# Locating things without depth

## Facts (verified in several episodes)
- Cameras: `head_camera` fixed above and behind the table looking forward-down (image right = world
  +x, image up = forward); `left_camera`/`right_camera` on the wrists, 30° off the approach, about
  6.5 cm behind and 5 cm toward the back of the hand from the TCP. 640x480 pinhole, no distortion (`D.intrinsics`, `D.camera_T`).
- Images cost no sim time. `img, rgb, Tc = await D.snapshot(cam)` gives the message, the RGB array and
  the camera pose for the arm joints at that moment. Mask functions and `blobs(rgb=)` accept the message or the array.
- Head pixel → plane (`D.pixel_to_plane`) is good to 3–10 mm for a flat feature at a known height;
  1 cm of height error moves the point ~8 mm along the ray. Box blobs include their visible side faces,
  which pull a whole-blob centre 0.9–3 cm toward the robot: use `D.top_face(rgb, blob)` (the brighter,
  lit-from-above part) projected at the top height, or the wrist camera.
- Table height: in every episode that measured it the table top was 0–5 mm above the arm-base height
  (`D.base_T("left")[2, 3]`).
- Wrist camera pointing down from 8–15 cm: 1–2 mm on the object's top plane (`D.wrist_locate`, which
  refuses blobs cut by the image border: one such blob put an estimate 4 cm off). The
  TCP point projects near column 319.5, row ~300; objects below it appear higher in the image, so never
  aim at a pixel — project.
- Two-view triangulation of the same distinct point (corner, hole, tip, rim centre) gave 0.03–6 mm ray
  gaps; curved outlines are not the same point from two views (3–5 cm off). Rim centres of cups, vases
  and bottle mouths triangulated head + wrist to 0.1–4 mm where the head alone was 2–3 cm off.
- At home each wrist camera sees only a strip ahead of its own arm (≥ ~0.3 m ahead of the base); the
  home grippers hide the bottom corners of the head image. An arm over an object moves its estimate
  (a container lip shifted 3 cm): measure with the arms out of the way.
- Head footprints near the image edges are inflated 1.4–1.8x: do not judge size there.
- The wooden table is orange-brown (hue ~19–22, saturation ~0.6): red masks wider than hue 345–10 or
  orange/yellow masks with saturation < 0.7 take the table (3 tasks lost a locate that way).
- Pixels picked by eye on enlarged crops (`D.save_crop(rgb, bbox, grid=10)`: lines every 10 image px
  with the image coordinates written on every 5th, so read pixels straight off; `ticks=True` only marks
  the borders; image u = max(0, bbox[0] − margin) + u_crop / scale; crops are for looking — run
  detectors on the raw arrays, a grid copy gave a garbage pose), in two views, then
  `D.triangulate` (a miss < 5 mm is necessary, not proof: a wrong pick along the same epipolar line
  gave 0.2 mm — confirm by projecting the point into a third view or crop; pick surface features that
  CROSS the epipolar line, not ones running along it, and never silhouette edges, which are different
  points from each camera — both gave wrong depths on a held ring) located corners, rims and slots where automatic matching
  failed (a cradle 4/4 by eye vs 0/2 automatic). Programs that locate automatically broke at their first
  real image in 5 of 7 tasks: accept by-eye pixel inputs and check the triangulation miss.
- Flat or propped: triangulate both ends of a placed part from the head and a wrist view (0 sim time
  with a camera already above); equal end heights = flat. A tool judged "in" by eye sat propped 1 cm
  on one end (2/2). A box pose came from warping the head image onto the table and rim planes (~1°,
  5 mm).

## Procedure
```python
img, rgb, Tc = await D.snapshot("head_camera")
mask = D.color_mask(rgb, (345, 10), s_min=0.42)         # hue range in degrees (wraps through 0)
found = D.blobs(mask, min_px=40, rgb=rgb)                 # largest first: n, uv, bbox, bottom_uv, px, clipped
if not found: raise RuntimeError("no red blob in head image")
top = D.blob_on_plane("head_camera", D.top_face(rgb, found[0]), z_top, Tc)  # center, yaw, length, width
```
1. Segment: `D.color_mask` (hue), `D.white_mask` (white), low `s_min` for pale colours; `D.close_mask`
   joins fragments; `mean_rgb` separates look-alikes. Drop blobs near the projected grippers.
2. Project on the right plane: object top for footprints, table height for `bottom_uv`; squares:
   `D.rect_on_plane`; straight edges: `D.line_on_plane`; rims and round objects: edge pixels on the rim
   plane → `D.circle_fit`. Unknown height: triangulate from head + a wrist view (`D.triangulate_blobs`
   refuses blobs cut by the image border).
3. Before closing on something small: hover 8–15 cm above, `D.wrist_locate`, re-centre (flat tops; for
   boxes the 30°-off wrist camera also sees side faces — use the brighter top face, `D.top_face`, then
   `D.rect_on_plane`: whole-blob centres were up to 7 mm off). Plan wrist views offline (`D.ik` →
   `D.camera_T` → `D.project` the targets, ≥80 px from the border); `down_R(yaw, tilt=-0.52)` makes the
   wrist camera look straight down.
4. Held objects (tubes, mugs, tools): measure them IN HAND with the other arm's wrist camera as a
   watcher (an empty arm parked 6–20 cm away with `D.look_at`; a holding arm's own camera is blocked by tall held parts, though it saw flat holed pieces in hand: 10/10 seated);
   parts rotate 0–48° in the grip during swings.
5. Identification (digits, categories, which object matches a picture, which end is the front):
   `D.save_crop(rgb, bbox, path, scale=3)` and look; a template shape score read a 2 as an 8. Upscaled
   crops identified the target in every episode that used them.
6. Moving scenes: difference two head images a known sim time apart (dojo-moving-objects). Watching a
   demonstration or an opponent: stay still, `D.wait_still` for the end of each motion (check `still`;
   pass moved_first=True when the motion may not have started yet), write down what
   moved where after each still phase (head crop before/after); the arm hiding half an object made two
   grasps miss until it moved out of the head view.
7. Thickness of a flat block from one head view: its visible side band (top-face edge row vs bottom
   edge row on the same edge, the bottom on the table plane) gave the thickness and grasps at derived heights
   held. A held tool point from one camera: the ray ∩ a sphere of the point's distance about the TCP
   (0.7 mm).

8. Known shapes (box, cylinder, frustum, T, prism): project the outline with `D.project` and fit pose and
   size to the mask (Gauss-Newton / Nelder-Mead seeded from `blob_on_plane`): 1–2 mm from the head alone
   where blob footprints were 1–3 cm off (7 tasks); upright cylinders: silhouette edge rays from two cameras.
9. Standing objects of unknown height: project the lowest silhouette row (the table contact) onto the
   table plane and step one body radius away from the camera (~1 cm; a top pixel on a guessed plane was
   >10 cm off; 5 tasks). Upright vs lying: decide from a wrist view (perspective makes tall upright
   objects look tilted in the head image).
10. Holes, slots, keyholes: the hole = filled mask − mask, or dark pixels inside the part's hull;
   triangulate its centroid (or a slot's two ends, SVD axis) from head + a wrist view: 0.15–0.4 mm
   (6 tasks); the head camera cannot resolve slots. Straight axes (posts, pegs, bolts, edges): intersect
   the two planes through each camera centre and its image line (0.1°, 0.5 mm; 4 tasks).
11. Regular arrays (cells, keys, cups, pegs): fit origin + pitch to the clearly seen members (residual
   < 1 mm) and derive half-hidden ones from the fit (their blobs read ~1 cm off; 4 tasks).

## Pitfalls that cost episodes
- Projecting a centroid on the table plane when the visible face is higher (shifts it away from the
  camera); whole-blob centres of boxes (side faces); a robot part as the largest blob.
- A single head estimate for a thin/small part; a far oblique wrist view (20 cm, 3.5 cm off).
