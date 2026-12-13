---
name: kitchen-perception
description: Find objects, surfaces, receptacles and fixture parts (handles, racks, doors, rims, buttons) from the PandaOmron RGB-D cameras in base:base coordinates with kinex.lib.kitchen - clouds, robot points and false clearance refusals, height-above-surface clusters, color masks, rim circles, pixel picks, door state, item identity and category.
---
# Kitchen perception (facts verified over several tasks)
- camera_left/right: torso, above/behind the arm; camera_wrist: fingers; 256x256, cx=cy=127.5, fx 221.7 torso/166.8 wrist,
  range ~5.5 m; scipy, cv2, PIL (no matplotlib/sklearn). `K.cloud(cam)`: rgb, P (HxWx3 base:base, NaN: no depth), im.
## Robot points and false clearance refusals
- `K.drop_robot(P, C, q, torso)` (posture AT CAPTURE) cuts links (r 0.15), hand (r_hand 0.05), base/mast/mount boxes and
  the approach streak (3 cm tube to 0.45 m ahead of the TCP); returns Nx3 or (P, C) (HxW masks on it crashed 5 tasks).
  `K.move_path(P=)`/`K.view_from_above(P=)` re-apply it at the CURRENT posture: pass a cloud taken in it (stale clouds
  kept hand residue, 3 tasks). Clearance clouds: torso cameras only; `K.scan_around` clouds are raw (3).
- Read the point each refusal names: about half were real (rims, spouts, walls, shelf lips: via point, or min_clear a few
  mm lower). Cut only the class you identified, re-plan. Left after drop_robot (exclude_q keeps them too):
  - on -approach behind link 7, moving with the hand: 0.2-0.7 m above a hand-down TCP (13 tasks), 0.37-0.38 m behind a
    pitched 22-45 deg hand (2): cut a 5 cm tube along -approach 0.15-0.75 m behind the TCP, keeping colour-distinct real
    parts (a spout head stood 4-8 cm beside it). 0.15-0.25 m from an upper-arm link (5 tasks): `r=0.2`.
  - over the arm base/mast just outside the mount box (under it at raised torso, 1-2 cm past it in y; 24 tasks): crop x
    -0.25..0.3, |y| < 0.22, z > 1.2 if nothing real. Seen once: a point at x 0.36 cropped as residue was real (stall).
  - streaks past 0.45 m under a hand high above its support (to 1.1 m, 3.7 cm off-axis; 7 tasks): `streak` = TCP height
    above the support + 0.05, `streak_r=0.04` - never on a cloud you measure items in.
  - trails along ONE torso camera's ray: from a held item into a basin, in gaps before items, off door and frame edges (7
    tasks; absent in the other camera, the wrist image or an empty-hand cloud): box-cut. Hand flying pixels (4):
    `r_hand=0.10-0.12`. Held item: `ignore=[tcp, target]` in `K.move_path`/`K.clearance`, ignore_r = its reach.
- Cuts and the arm hide real things: no clearance below ~0.11 m beside the capture arm; a capture arm hid a knob, bars, a
  shelf edge the next move hit (4 tasks): capture with the arm off the path. Add slabs for lips, edge-on undersides (5).
## Survey
- `K.scan_around` turns with the arm as it is (an out arm pushed doors shut: `K.tuck()` first) and a stalled step returns
  a partial view: check its `scan_around_stalled` line / `views` count (2 tasks). `P, C = await K.scene_points(("camera_left", "camera_right"))`; view `K.topdown_png(P, C, box)` + `finish(file=[path])`;
  boxes: any `K.box3`. A hand-down start pose's wrist camera looks down ahead: a free 0 s survey (centres ~1 cm, 9 tasks).
  `K.surface_z(P, box)` needs z bounds (open boxes read an oven or item top; racks: `K.face_png(P, C, box, view="side")`).
- `K.objects_on(P, C, z, box, with_points=False)` (robot-free cloud; min_height 0.004-0.005 for flat utensils) merges an
  item with its plate/board/bowl/tray (8 tasks: re-run with surface = the support's top), touching items (4; cell=0.005
  failed once: hue masks), items with appliances, walls, cabinets, door panels (8: box ending before the fixture face,
  max_height 0.25-0.3, reject item-oversized clusters). Far/white plates: fragments or none (4: min_pts ~4, white mask).
- Masks: `K.color_mask(rgb, hue=, sat=, val=)`, `K.blob(P, m & band, radius=0.08)` in a z band and box (wood reads
  red/orange, a tomato passed orange); by eye: `K.crop_png` + `K.pixel_point`. Running water (6 tasks): blue (hue 170-260,
  sat >= 0.15, ~80-440 px/camera when on) in a box under the spout (plates can be blue); clearance: cut 3 cm round it.
- Shelf fronts: a low percentile over a loose box (`K.near_edge` pct 1-5) took frame/door/bin points and read 0.15-0.26 m
  too near (2 episodes: opened over no support; hit the edge). Use a 2-3 cm z-slice of the shelf plane between the walls,
  x histogram in 1 cm bins: front = first DENSE bin (near the plateau count); re-measure so after an insert stall.
## Measuring items, wrist close-ups
- Under a hovering hand measure on `K.drop_robot(..., streak=0)` (the 0.45 m tube erased an item's middle: centre 1.6 cm
  off) or view_from_above's cloud, keeping z < expected top + 1 cm (the streak above became the "top").
- Torso centres: closed items 1-6 cm short (8 tasks; 4 cm by a basin's back wall), open bowls 4 cm far (inner wall),
  one-camera items 1.4 cm aside; a partly seen plate (image edge/occluded): objects_on median 6 cm toward the seen part (2
  tasks): centre = `K.fit_circle` on its edge. No fixed offsets (+3 cm put a bowl 7 cm off): re-measure by wrist.
- Robust top = 80-90th pct z of a cluster (98th-pct blob/objects_on tops: 1-12 cm high); top face = points within 6-10 mm
  -> centre = xy mean, yaw `cv2.minAreaRect`, widths/10 deg; round items z = (support+top)/2. Bowl/pile: top-down wrist
  cloud, fit z = a + br^2 + cx + dy (refit w/o residuals > 5 mm), items = residual > 7-8 mm; re-view per pick.
- Rims: crop tight (cut at a neighbour's face), band 1-1.5 cm under the robust top, RANSAC (3 points -> circle, r within
  the object's extent, inliers within 4 mm, `K.fit_circle` on the best set) or `K.fit_circle` + 3 refits within 1.5 cm.
  `K.fit_circle` has no quality flag (r 0.35 from 24 points, a holder 0.2 m off: 3 tasks): check inliers and r. Wrist
  clouds: drop 2 cm round the TCP axis (a 5 mm column fit r 0.005, 4 tasks). Torso rim z: band cropped z < support + 0.2.
- Faces: `K.near_edge` (tight box), `K.fit_plane`; handles, buttons 1.5-20 mm proud; closed door = one depth across the
  front; `K.door_angle(P, hinge, zband=, s_range=)` (no zband: latched onto the carcass, 2 tasks); lids `K.surface_tilt`.
- `K.view_from_above(target, height, P=P_torso)`: one checked straight line; height = CAMERA height (TCP ~0.1 m lower, ~5
  cm aside; image centre = target; 0.15-0.2 under wall cabinets); raises IKFailed / RuntimeError (miss > 5 cm). Use the
  cloud it RETURNS (fingers NaN'd): a fresh `K.cloud("camera_wrist")` keeps finger points at ~TCP + 0.05 that became tops
  and rims (7 tasks): cap z below the TCP and at torso top + 1 cm. Never merge wrist clouds into clearance clouds.
- Image left = TCP x (closing axis), up = TCP y: rot_down(pi/2) = forward up, +y left; level hand closing +y upright,
  flipped wrist 180 deg, vertical closing axis 90 deg (4 tasks; check by 2 `K.pixel_point`). Labels: wrist
  `K.crop_png(..., scale=6)` from <= 0.2 m, turned upright.
## Identity, category, "empty"
- Identify by shape, size, stem, texture from a wrist view or `K.crop_png` <= 0.2 m away (torso crops <= 1.5 m): red round
  (tomato, apple, onion, pepper) and yellow/orange items were confused (4 tasks). Seen once: rotten = dark brown, fresh
  = brighter. Goal counts fix identities ("2 onions": the odd colour was the 2nd); category racks: read
  contents (2 tasks); a category word covers all. Unclear (fruit or vegetable?): best guess; if every goal looks met and
  0.4 m + 1 s ends nothing, move the ambiguous item to the other one FIRST (3 episodes re-tested basins/waits instead).
- Fixtures: a toaster (2/4 slots + levers) stood nearer than the toaster oven (glass door + dial) in 2 episodes (a bowl
  was carried to the toaster): zoom (`K.crop_png`) every candidate box in the 360 survey BEFORE grasping.
- Never call a fixture empty from one view: occluded torso and high wrist views missed a dark rack item (2 episodes), a
  level wrist view + hue mask did; items behind open doors/seams sat at image edges (6 tasks): back off/open both doors.
## Hold and release checks
- `K.held_pixels` counts anything within 16 cm of the wrist camera: ref and checks >= 0.2 m clear of surfaces (near ones
  read 1.3-2.4x, up to 14820; a ref beside a fridge shelf gave false 'slipping', a reading 2 cm over the pick spot false
  'held', 3 tasks). Presence, not grip: false 'held' after closing on air or beside a released item (13 tasks,
  2200-5500 px); a wrist roll/re-pitch changed it 20-70 % while held (6): re-take ref after re-orienting.
- Empty hand ~700-860 px; carry_to takes any ref: a post-slip ref (738) gave 'arrived'/'timeout' empty-handed (2 tasks),
  2 more "placed" nothing (`K.place_down` read 'landed' on an empty hand too). Thin items held at the fingertips read
  about the same: with so small a ref carry checks judge only the ratio (no absolute 'dropped'): confirm the item in the
  wrist image before every leg; slipping = < 75 % of ref.
- Blind to tilt (rises are never flagged): pinched bowls/boxes sagged 15-22 deg or slid to a rim pinch at px +3..-21 % (3
  tasks): before placing, measure tilt (rim/top points + `K.fit_plane`) - a 19.5 deg bowl landed 3-4 cm early.
- `K.points_near(P, old_xy, radius=r_item + 0.01 or more, zmin=surface + 0.005, zmax=surface + 0.03)`: 0-20 = left the
  support (no hold check); 0 can mean the raised arm hides it (4 tasks). Release: lift 5-6 cm, see empty fingers (wrist image).
