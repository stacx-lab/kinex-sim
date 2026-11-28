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
- Far or oblique views are 1-5 cm off on small objects (six tasks): before every grasp or press re-measure from
  the wrist camera 0.10-0.20 m away, looking straight at the target (`rgb, P, im = await K.view_from_above(p, 0.15)`).
- The cameras also see the robot itself: `P, C = K.drop_robot(P, C, q, torso)` with the posture at capture time
  removes arm, fingers, torso and camera mast (left in, they read as obstacles 1-4 cm away); lower `r` when the
  target sits right under the fingers.
- The start pose can hide a tall object behind the hand, and torso cameras see only its front face (centre about
  5 cm off): look again from the wrist camera before acting.

## Procedures
- Whole scene: `P, C = await K.scene_points()` (merged valid points + colors). Top-down view for yourself:
  `K.topdown_png(P, C, box)` and `finish(..., file=[path])`.
- Boxes take any `K.box3` form: `[[xmin,ymin,zmin],[xmax,ymax,zmax]]`, `[[xmin,ymin],[xmax,ymax]]`, `[xmin,xmax,ymin,ymax]`.
- Support surface height: `z = K.surface_z(P, box)` (dominant horizontal z bin; counters, shelves, rack plates, trays).
- Objects on it, without color assumptions: `objs = K.objects_on(P, C, z, box_xy)` -> center, lo/hi extents, top,
  median rgb, size. Match objects to the instruction by size and median color, and confirm in the image.
- Color masks when needed: `m = K.color_mask(rgb, hue=(lo, hi), sat=(s0, s1), val=(v0, v1))` (hue degrees, wraps when
  lo > hi), then `b = K.blob(P, m & (P[..., 2] > z + 0.005), radius=0.08)`. Restrict masks by height band and box:
  wood cabinets match "red", items in the sink match counter items.
- The model can pick: look at the image, choose the pixel (u = column, v = row), `p = await K.pixel_point(cam, u, v)`;
  `await K.crop_png(cam, u0, v0, u1, v1)` zooms into small controls and labels first.
- Bowls, cups, plates: rim points = top 10-20 % z of the object's points; `center, r = K.fit_circle(rim[:, :2])`.
  Diameters from component extents tell "smaller/larger" apart.
- Vertical faces (drawer fronts, door faces, panels): `K.near_edge(P, box)` = low-percentile x of the points in a
  thin band; `normal, c = K.fit_plane(points)`; handles and bars are points 1.5+ cm proud of the face; seams are
  depth gaps along a row. `K.face_png(P, C, box)` shows a panel straight on (knob markings, labels, seams).
- Doors: closed = one depth across the whole front (median x per y bin within 2 mm). An open door's angle: fit its
  face with banded inliers from a camera that sees it broadside, or `K.door_angle(P, hinge)`; an unbanded fit once
  latched onto another surface - check in `K.topdown_png`. Bottom-hinged doors: fit x = a + b*z over z-slices.
- Lids and flat tops: `K.surface_tilt(P, center_xy, radius, zlo, zhi)` -> tilt in degrees (seated < 1 deg).
- Hinged parts seen edge-on (a standing lid): take a thin vertical slice of the cloud and look at its profile.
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
- matplotlib is not installed (PIL and cv2 are). The wrist image's up/down follows the hand's roll (it was upside
  down or rotated 90 deg in three tasks): read directions from the cloud, not from the picture.
- From 5 cm away the fingertips hide the bottom rows of the wrist image: read depth above them.
- Look at the images before committing to a fixture: a stainless fridge next to the oven was mistaken for the oven.
