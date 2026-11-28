---
name: kitchen-perception
description: Find objects, surfaces, receptacles and fixture parts (handles, racks, doors, rims, buttons) from the PandaOmron RGB-D cameras in base:base coordinates with kinex.lib.kitchen - clouds, robot points and false clearance refusals, height-above-surface clusters, color masks, rim circles, pixel picks, door state, item identity and category.
---
# Kitchen perception
## Facts (verified over several tasks)
- camera_left/right on the torso (behind/above the arm, looking forward-down), camera_wrist along the fingers; 256x256,
  depth mm, cx = cy = 127.5, fx 221.7 torso / 166.8 wrist, range ~5.5 m, free to read; scipy, cv2, PIL (no matplotlib,
  sklearn). `rgb, P, im = await K.cloud(cam)`: HxWx3 base:base (NaN = no depth).
## Robot points and false clearance refusals
- `K.drop_robot(P, C, q, torso)` (posture AT CAPTURE) cuts links (r 0.15), hand (r_hand 0.05), base/mast/mount boxes and
  the approach streak (3 cm tube to 0.45 m ahead of the TCP); returns Nx3 ((P, C) with C = rgb; HxW masks on it crashed
  5 tasks). `K.move_path(P=)`/`K.view_from_above(P=)` re-apply it at the CURRENT posture: pass a cloud taken in it (stale
  clouds kept hand residue, 3 tasks). Clearance clouds: torso cameras only; `K.scan_around` clouds are raw (3 tasks).
- Read the point each refusal names: about half were real (rims, spouts, walls: via point, or min_clear a few mm lower).
  Cut only the class you identified, re-plan. Still left after drop_robot:
  - 0.2-0.7 m straight above a hand-down TCP (-approach axis behind link 7, moves with the hand; 12 tasks): cut a 5 cm
    tube along -approach 0.15-0.75 m behind the TCP, keeping colour-distinct real parts (a spout head stood 4-8 cm
    beside it). 0.15-0.25 m from an upper-arm link (5 tasks): `r=0.2`.
  - over the arm base/mast outside the mount box (x -0.25..0.3, |y| < 0.15, z > 1.2; 13 tasks): crop if nothing real.
  - streaks past 0.45 m under a hand high above its support (to 1.1 m, 3.7 cm off-axis; 6 tasks): `streak` = TCP
    height above the support + 0.05, `streak_r=0.04` - never on a cloud you measure items in.
  - trails along ONE torso camera's ray: from a held item into a basin, in empty gaps before items, off door and frame
    edges (7 tasks; absent in the other camera, the wrist image or an empty-hand cloud): box-cut. Hand flying pixels (4):
    `r_hand=0.10-0.12`. Held item: pass `ignore=[tcp, target]` to `K.move_path`/`K.clearance`, ignore_r = its reach.
- Cuts and the arm hide real things: no clearance below ~0.11 m beside the capture arm; a capture arm hid a knob, bars, a
  shelf edge the next move hit (4 tasks): capture with the arm off the path. Add slabs for lips, edge-on undersides (5).
## Survey
- `P, C = await K.scene_points(("camera_left", "camera_right"))`; view `K.topdown_png(P, C, box)` + `finish(file=[path])`;
  boxes: any `K.box3`. A hand-down start pose's wrist camera looks down ahead: a free 0 s survey (centres ~1 cm, 9 tasks).
- `K.surface_z(P, box)` needs z bounds (open boxes read an oven or item top; racks: `K.face_png(P, C, box, view="side")`).
- `K.objects_on(P, C, z, box, with_points=False)` (robot-free cloud; min_height 0.004-0.005 for flat utensils) merges an item
  with its plate/board/bowl/tray (8 tasks: re-run with surface = the support's top), touching items (4; cell=0.005 failed
  once: hue masks) and items with appliances, walls, drawer walls, door panels (7: box ending before the fixture face,
  max_height 0.25-0.3, reject clusters bigger than an item). Far (2-4 m) flat items: fragments or none (2: topdown_png).
- Masks: `K.color_mask(rgb, hue=, sat=, val=)`, `K.blob(P, m & band, radius=0.08)` (None if empty) in a z band and box
  (wood reads red/orange, a tomato passed an orange mask). By eye: `K.pixel_point(cam, u, v)` after a `K.crop_png` zoom.
  Running water (6 tasks): blue points (hue 170-260, sat >= 0.15-0.4, ~100-370 per torso camera) in a box under the
  spout only (plates can be blue); clearance: cut a 3 cm cylinder round the stream.
## Measuring items
- Under a hovering hand measure on `K.drop_robot(..., streak=0)` (the 0.45 m tube erased an item's middle: centre 1.6 cm
  off) or view_from_above's cloud, keeping z < expected top + 1 cm (the streak above became the "top").
- Torso centres are biased by shape: closed items 1.5-6 cm short (7 tasks; 4 cm by a basin's back wall), an open bowl
  4 cm too far (far inner wall), one-side-camera items 1.4 cm sideways. No fixed offsets (+3 cm put a bowl 7 cm off):
  re-measure from the wrist before grasping.
- Robust top = 80-90th pct z of a per-item cluster (98th-pct "tops" of blob/objects_on read 1-12 cm high); top face =
  points within 6-10 mm -> centre = xy mean, yaw `cv2.minAreaRect`, widths every 10 deg; round items z = (support+top)/2.
  Bowl or pile: top-down wrist cloud, fit z = a + b r^2 + c x + d y (refit without residuals > 5 mm), items = residual
  > 7-8 mm, cluster; re-view after each pick.
- Rims: crop tight (cut at a neighbour's face), band 1-1.5 cm under the robust top, RANSAC (3 points -> circle, r within
  the object's extent, inliers within 4 mm, `K.fit_circle` on the best set) or `K.fit_circle` + 3 refits within 1.5 cm.
  `K.fit_circle` has no quality flag (r 0.35 from 24 points, a holder 0.2 m off: 3 tasks): check inliers and r. Wrist
  clouds: drop 2 cm round the TCP axis (a 5 mm column fit r 0.005, 4 tasks). Torso rim z: band cropped z < support + 0.2.
- Faces: `K.near_edge`, `K.fit_plane`; handles, buttons 1.5-20 mm proud; closed door = one depth across the front;
  `K.door_angle(P, hinge, zband=, s_range=)` (no zband: latched onto the carcass, 2 tasks); lids `K.surface_tilt`.
## Identity, category, "empty"
- Identify by shape, size, stem and texture together, from a wrist view or `K.crop_png` at <= 0.2 m (torso crops only
  <= 1.5 m): red round items (tomato, apple, onion, pepper) and yellow/orange ones were confused in 4 tasks. Seen once:
  rotten = dark brown (rgb ~77,37,19) vs fresh ~156,91,74. Goal counts fix identities ("2 onions": the odd-coloured item
  was the second); category racks: read their contents (2 tasks); a category word covers every member.
- Unclear category (fruit or vegetable?): place by best guess; if every goal looks met and 0.3 m + 1 s ends nothing, move
  the ambiguous item to the other category FIRST (3 episodes re-tested basins and waits; it never moved).
- Never call a fixture empty from one view: a door-occluded torso cloud and a high wrist view missed a dark item on an
  oven rack (2 episodes lost to decoys); a level wrist view just over the door edge + hue mask found it. Items behind an
  open door or seam showed only at an image edge (6 tasks): back off or open both doors before concluding.
## Wrist close-ups
- `K.view_from_above(target, height, P=P_torso)`: one checked straight line; height = CAMERA height (TCP ~0.1 m lower,
  ~5 cm aside; image centre = target; 0.15-0.2 under wall cabinets); raises IKFailed / RuntimeError (miss > 5 cm). Use
  the cloud it RETURNS (fingers NaN'd): a fresh `K.cloud("camera_wrist")` keeps finger points at ~TCP + 0.05 that became
  tops and rims (7 tasks): cap z below the TCP and at torso top + 1 cm. Never merge wrist clouds into clearance clouds.
- Image left = TCP x (closing axis), up = TCP y: rot_down(pi/2) = forward up, +y left; a level hand closing +y is
  upright, the flipped wrist 180 deg, a vertical closing axis 90 deg (4 tasks; check with two `K.pixel_point` picks).
  Labels, dials: `K.crop_png("camera_wrist", u0, v0, u1, v1, scale=6)` from <= 0.2 m, rotated upright with PIL.
## Hold and release checks
- `K.held_pixels` counts anything within 16 cm of the wrist camera: ref and checks >= 0.2 m clear of surfaces (near ones
  read 1.3-2.4x, up to 14820). Presence, not grip: false 'held' after closing on air or beside a released item (13
  tasks, 2200-5500 px); a wrist roll/re-pitch changed it 20-70 % while held (6): re-take ref after re-orienting; rises
  are never flagged; small items (ref < ~2100): an empty hand (~740) reads 'slipping', not 'dropped'. See the wrist image.
- `K.points_near(P, old_xy, r >= item radius + 0.01, zmin=surface + 0.005, zmax=surface + 0.03)`: 0-20 = left the support
  (not a firm grip); 0 can mean the raised arm hides it (4 tasks). Release: lift 5-6 cm, see empty fingers (wrist image).
