---
name: kitchen-perception
description: Find objects, surfaces, receptacles and fixture parts (handles, racks, doors, rims, buttons) from the PandaOmron RGB-D cameras in base:base coordinates with kinex.lib.kitchen - clouds, height-above-surface clusters, color masks, rim circles, pixel picks, door state.
---
# Kitchen perception

## Facts (verified over several tasks)
- Cameras: camera_left / camera_right on the torso (behind and above the arm, looking forward-down), camera_wrist on the
  hand looking along the fingers. 256x256 RGB, depth 16UC1 in millimetres (0 = missing), pinhole, cx = cy = 127.5,
  fx = 221.7 (torso) / 166.8 (wrist). Reading a camera costs no sim time.
- `rgb, P, im = await K.cloud(cam)` gives HxWx3 points in base:base (NaN where no depth), using the image-stamped TF.
  The three cameras agree within about 1 cm on objects seen well.
- Far or oblique views are 1-5 cm off on small objects (seen in three tasks): before every grasp, move the wrist camera
  about 0.10-0.17 m above or in front of the target, looking straight at it, and re-measure.
- The cameras also see the robot's own arm and fingers: `P, C = K.drop_robot(P, C, q, torso)` with the posture at
  capture time before segmenting, or move the arm out of view first.

## Procedures
- Whole scene: `P, C = await K.scene_points()` (merged valid points + colors). Top-down view for yourself:
  `K.topdown_png(P, C, box)` and `finish(..., file=[path])`.
- Support surface height: `z = K.surface_z(P, box)` (dominant horizontal z bin; counters, shelves, rack plates, trays).
- Objects on it, without color assumptions: `objs = K.objects_on(P, C, z, box_xy)` -> center, lo/hi extents, top,
  median rgb, size. Match objects to the instruction by size and median color, and confirm in the image.
- Color masks when needed: `m = K.color_mask(rgb, hue=(lo, hi), sat=(s0, s1), val=(v0, v1))` (hue degrees, wraps when
  lo > hi), then `b = K.blob(P, m & (P[..., 2] > z + 0.005), radius=0.08)`. Restrict masks by height band and box:
  wood cabinets match "red", items in the sink match counter items.
- The model can pick: look at the image, choose the pixel (u = column, v = row), `p = await K.pixel_point(cam, u, v)`.
- Bowls, cups, plates: rim points = top 10-20 % z of the object's points; `center, r = K.fit_circle(rim[:, :2])`.
  Diameters from component extents tell "smaller/larger" apart.
- Vertical faces (drawer fronts, door faces, oven face, rack front edge): `K.near_edge(P, box)` = low-percentile x of
  the points in a thin z/y band; `normal, c = K.fit_plane(points)` gives a face's direction (door angle = atan2 of the
  normal's xy); handles are a few-cm step in depth at a door's free edge.
- Door open or closed: a flat depth plane across the whole front (window + keypad) means closed. Judge a door's angle
  from a top-down occupancy grid of a z-slice, not from a fitted line (a line fit misread an open door twice).
- Hold check: after lifting, `K.points_near(P, old_center, r, zmin=surface + 0.01)` near zero = the object left its
  support; and the wrist image shows it between the fingers. Release check: wrist image shows empty fingers (a curled
  item stayed hooked on a finger once).
- Keep measured points in odom (`K.to_odom(p, await K.odom())`) so they survive base motion and contact shoves.

## Recognizing fixtures (as they appeared in recorded scenes; confirm in the image)
- Sink: a dark basin whose points lie below the counter height; a faucet with a lever beside it, spray head above.
- Oven: dark door hinged at the bottom (open = sloping toward the robot), racks/trays inside; a stainless fridge
  can stand right beside it. Microwave: box with a window and a keypad strip; handle on the free edge.
- Fridge: tall stainless doors, shelves and door bins; drawers low. Dishwasher: door hinged at the bottom under the
  counter with pull-out racks. Cabinets: doors above or below the counter; shelves inside.

## Pitfalls seen
- An empty mask makes numpy percentiles raise and aborts the whole program mid-motion: `K.blob` returns None instead;
  check for None before moving.
- matplotlib is not installed (PIL and cv2 are). The wrist image's up/down follows the hand's roll (it looked
  rotated 180 deg once): read directions from the cloud, not from the picture.
- Look at the images before committing to a fixture: a stainless fridge next to the oven was mistaken for the oven.
