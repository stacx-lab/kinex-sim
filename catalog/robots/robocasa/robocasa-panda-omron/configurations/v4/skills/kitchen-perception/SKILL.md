---
name: kitchen-perception
description: Find objects, surfaces, receptacles and fixture parts (handles, racks, doors, rims, buttons) from the PandaOmron RGB-D cameras in base:base coordinates with kinex.lib.kitchen - clouds, height-above-surface clusters, color masks, rim circles, pixel picks, door state.
---
# Kitchen perception

## Facts (verified over several tasks)
- camera_left/right on the torso (behind and above the arm, looking forward-down), camera_wrist along the fingers;
  256x256, depth mm (0 = missing), cx = cy = 127.5, fx 221.7 torso / 166.8 wrist, range ~5.5 m, free to read; scipy,
  cv2, PIL exist (no matplotlib, sklearn). `rgb, P, im = await K.cloud(cam)`: HxWx3 base:base (NaN = no depth). Far
  views are 1-5 cm off, torso cameras see front faces only (centre ~5 cm short): re-measure from the wrist.

## Robot points and false clearance alarms
- `K.drop_robot(P, C, q, torso)` (posture AT CAPTURE) removes links (r 0.15), hand (r_hand 0.05), base/mast boxes and
  the approach-axis streak (3 cm tube to 0.18 m ahead of the TCP). It returns flat Nx3 ((P, C) with C): pass rgb as C to keep colours
  aligned (HxW masks on its output crashed 5 tasks). `K.move_path(P=)` and `K.view_from_above(P=)` re-apply it
  with the CURRENT posture (`K.clearance` with exclude_q): pass a cloud taken in it (reused clouds kept robot points).
- Still left - read the point a refusal names, cut only its class, re-plan: a streak beyond 0.18 m under a high hand
  (objects_on lists it as a thin tall "object" on the hand's axis; 4 tasks: `K.drop_robot(..., streak=0.45)` on the
  cloud before passing it); flying pixels around the hand (6: `K.drop_robot(..., r_hand=0.10-0.15)`, or `ignore=`); camera-mount residue behind/above the arm
  base (5: crop x > 0.1 if nothing real is there); trails along one torso camera's ray from thin tall items (4: absent
  in the other camera and the wrist image); the held item (`ignore=[tcp, target]`, ignore_r = its reach); water. Real
  fixture points need a via point. Cuts erase real things: no clearance below ~0.11 m beside the capture arm, and the
  tube eats an item under a hovering hand (measure it with `streak=0`).
- Torso cameras miss shelf lips and see cabinet/microwave undersides edge-on: add synthetic slab points (4 tasks).

## Survey
- `P, C = await K.scene_points(("camera_left", "camera_right"))` (torso only for clearance clouds); see it via `K.topdown_png(P, C, box)` + `finish(file=[path])`; boxes: any `K.box3`.
- `K.surface_z(P, box)` needs z bounds (open boxes returned an oven or item top). Seen once: a wire rack returned the
  floor below it - read racks in `K.face_png(P, C, box, view="side")`.
- `K.objects_on(P, C, z, box, with_points=False)` on a robot-free cloud (min_height 0.004 for flat utensils) merges
  items with their plate/board/bowl (7 tasks: re-run with surface = the support's top), touching items (4: hue masks
  or cell=0.005) and items with appliances or walls (8: box ending before the fixture face, max_height 0.25-0.3).
  Seen once: a plate 2-3 m away gave fragments (min_pts=5). It clusters any points, e.g. z = height above a fit.
- Masks: `K.color_mask(rgb, hue=, sat=, val=)`, `K.blob(P, m & band, radius=0.08)` (None if empty: check before moving)
  inside a z band and box (wood reads red/orange). Seen once: a plate changed colour between episodes - find
  receptacles by shape. By eye: `K.pixel_point(cam, u, v)` (u = column) after a `K.crop_png` zoom.
- Rooms: odom scan clouds as top-down maps per z band (visible floor = free; stools, plinths below the counter band
  = surface_z +- 1 cm). A counter ends where its counter-band run stops (a separate counter of equal height is not
  its continuation); an island's seating side has a row of stools under its overhang (5 tasks).
- Running water (5 tasks) = blue points under the spout (hue 170-260, sat >= 0.15-0.4, ~100-200 per torso camera):
  count them there to verify on/off; for clearance cut a 2.5-3 cm cylinder around the water stream, keep the spout head.

## Measuring items
- Robust top = 80-90th pct z of a clean per-item cluster (the 98th-pct "top" of blob/objects_on read 1-12 cm high);
  top face = points within 6-10 mm of it -> centre = xy mean, yaw by `cv2.minAreaRect`; distrust sparse faces (seen
  once: 57 points put a finger on a cube). Round items: z = (support + top) / 2. Widths every 10 deg over the top face.
- Items in a bowl or pile (colour found 1 of 3-4 cubes, 2 tasks): top-down wrist cloud, robust fit z = a + b r^2 + c x
  + d y (refit without residuals > 5 mm), items = residual > 7-8 mm, cluster, top faces; re-view there after each pick.
- Rims: crop tight (cut at a neighbouring fixture's face), band 1-1.5 cm under the robust top, then RANSAC (3 points
  -> circle, r bounded by the object's extent, inliers within 4 mm, `K.fit_circle` on the best set; 3 tasks) or
  `K.fit_circle` + 3 refits on points within 1.5 cm (3 tasks). Plain top-band fits took in handles, fixtures, finger
  points (r 0.005-5 m, 10 tasks) and fit ~1 point silently: check inliers and r. Wrist refits agreed within 3 mm.
- Faces: `K.near_edge`, `K.fit_plane`; handles, buttons = points 1.5-20 mm proud; `K.face_png` front or `view="side"`.
  Closed door = one depth across the front (median x per y bin within 2 mm); `K.door_angle(P, hinge, zband=, s_range=)`
  -> (absolute angle, count, top 5) latched onto the carcass without zband (2 tasks). Lids: `K.surface_tilt` (< 1 deg).

## Wrist close-ups
- `K.view_from_above(target, height, P=P_torso)`: one checked straight line; height = CAMERA height (TCP ~0.1 m lower,
  ~5 cm aside; image centre = target); raises IKFailed / RuntimeError (miss > 5 cm). Under wall cabinets use 0.15-0.2
  (higher views hit them, 2 tasks). Fingertip and streak points under the TCP stay in its cloud and became the "top"
  (rim r 0.005, tops 2-9 cm high, 6 tasks): keep points below the torso-measured top + 1 cm, or a colour mask.
- Image left = TCP x (closing axis), image up = TCP y (approach x closing): rot_down(pi/2) = forward up, +y left; a
  level hand closing +y is upright, the flipped wrist 180 deg, a vertical closing axis 90 deg (4 tasks); check with
  two `K.pixel_point` picks. Labels, dials, dot diagrams: `K.crop_png("camera_wrist", u0, v0, u1, v1, scale=6)` from
  <= 0.2 m (seen once: a pointer dot only at ~9 cm), rotated upright with PIL; torso crops failed (2 tasks).

## Hold and release checks
- `ref = await K.held_pixels()` right after the lift, away from surfaces (empty hand ~700, long item ~5700); < 75 % of
  ref = slipping, < 35 % dropped; recheck every leg (`K.carry_to`/`K.carry_turn` do); small items: see the wrist image.
- Torso band `K.points_near(P, old_xy, r >= item radius + 0.01, zmin=surface + 0.005, zmax=surface + 0.03)`: lifted
  items left 0-20 points (20+ tasks); the raised arm hid the spot in 4 (0 = occluded): check that the support around
  it is visible. It proves "left the support", not a firm grip (a fingertip pinch passed, then slid out).
- A descent ending > 8 mm above target on a small item landed a finger on it: lift, re-measure, do not close (2 tasks).
  Release: lift 5-6 cm and see empty fingers in the wrist image.
