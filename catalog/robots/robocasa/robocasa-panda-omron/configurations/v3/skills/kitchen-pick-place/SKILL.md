---
name: kitchen-pick-place
description: Grasp, carry and place kitchen objects with the PandaOmron - sizing a grasp to the 8 cm gripper, top-down, rim, side and shelf grasps (pitch by clearance), carrying without drops (ramped base, no turns near counters, no joint moves near standing objects), placing on counters, into cabinets, drawers, sinks, microwaves, toaster ovens, jars and bowls, hold checks and the 0.3 m retreat.
---
# Pick and place

## Facts (verified over several tasks)
- Friction grasps only. The fingers open about 8 cm: an item 7-7.5 cm wide needs the hand centred to within its
  margin per side (a potato straddled from a hover 1.35 cm off was pushed away five times; a bun with 3.5 mm per side
  held after re-centring). Measure widths every 10 deg from a top-down wrist view and close across the narrowest.
- Fingertips sit about 1.3 cm beyond the TCP; the palm about 4 cm above it; the hand body is about 0.2 m wide along
  the closing axis and the wrist links 6-8 cm thick - they, not the fingertips, hit shelf lips, sink walls and jars.
- The floor is out of reach (no IK below about 0.2-0.3 m): an item that falls ends the episode. Drops and knock-overs
  ended four episodes - the top failure cause.
- Re-measure from a close straight-on wrist view before every grasp (torso views were 1-5 cm off; low items 2 cm too
  close to the robot). Round items: centre z = (support + top) / 2; visible-point medians read 2-3 cm high.
- Placements registered only once the open hand was 0.23-0.3 m from the item (0.09-0.21 m was not enough in five
  tasks): finish with `K.retreat()` (moves at least 0.3 m) and wait 1 s. Items dropped into a jar or drawer
  registered on landing in two tasks and during the retreat in a third: retreat anyway.

## Grasps
- Top-down (small items on counters, plates, in sinks): hover 0.08-0.10 m above, re-measure, closing axis across the
  narrow side, straight descent to centre height, close 0.6 s, lift 0.08-0.15 m. Next to a tall fixture or wall, turn
  the closing axis along it and tilt the approach 15-35 deg away from it (`K.rot_axes`), chosen by `K.clearance`.
- Flat utensils: TCP at support + 0.013-0.02, closing across the handle 1.5-3.5 cm past the neck (width profile along
  the long axis finds head and neck); `K.objects_on(min_height=0.004)` sees them.
- Rim pinch (bowls, cups, baskets): TCP = centre + (r_outer - 0.007), z = rim - 0.02..0.04, hand down, closing radial.
- Side grasp from a shelf, cabinet or fridge: pitch 20-50 deg down, chosen by the wrist's clearance to the shelf lip and
  ceiling (35-45 deg in fridges and low compartments; 20-25 deg under tall shelves); pre-grasp 0.10-0.12 m back, line in
  to centre + 0.6-1 cm at mid or wrapper height (an upper-half grip dropped a cupcake), close 0.7 s, lift 3-5 cm, back
  out straight before lowering. Square boxes: approach square to a face (measure the yaw from the front profile).
- Far items with no hand-down IK: tilt the approach 35 deg off vertical along the bearing.
- Handled pitchers: hook horizontally through the handle, grip command 0.25. Always open the gripper before a grasp.

## Carry without drops (two episodes lost to base turns, one to a joint-space retreat)
- Check the hold right after the lift: `K.points_near(P, old_xy, r, zmin=surface + 0.005, zmax=surface + 0.03)` near 0.
- Move the base at constant heading (sideways and forward/back) where possible; turns only away from counters, with the
  arm tucked, `accel=0.3`, at most 90 deg per step (`K.drive_by` splits larger turns). Carry low over counters.
- Near standing objects move only by straight lines (`K.move_path`); a joint-space retreat swept a placed pitcher off.
- Prefer an arm swing with the base still when both spots are in reach (`K.reach_options(target, offsets=...)` checks
  several base offsets at once); look at the wrist image after every base leg.

## Placing
- Counter, tray, plate: descend to surface + hang + 1-3 cm (hang = how far the item sits below the TCP), accept the stall,
  `K.hold()`, open. Wedged items (lid between open fingers): open, shift 8 mm along the closing axis, lift. Then retreat.
- Second item on a tray: at least 11 cm from the first along the closing axis.
- Cabinet shelf: torso 0.34, hand pitched 25-45 deg (a top-down-held utensil stays level at 45 deg with the closing axis
  in the vertical plane), pre-pose outside the lip, line in to front edge + 0.10 at shelf + 0.075 + hang, open, line
  back out; `K.clearance` > 2 cm on the insert. Low item to a high shelf: back the base, one joint move to a level
  pre-place (j7 rolled by pi keeps a bottle upright), lower by torso after `K.hold()`.
- Drawer under a counter: release in the gap between the drawer front's top and the counter edge, 2.5-5 cm above the
  front (measure both in a side slice, `K.face_png(view="side")`); the item falls in.
- Sink: map median z on a 5 cm grid to find the basin floor and a free cell; lower to just under the rim, open.
- Microwave: move only by checked straight lines with every link below the open door's bottom edge; under the door to a
  pre-insert pose, `rot_forward(15)`, line in, lower to 1 cm above the plate, open, back out horizontally (no up leg).
- Toaster oven: the slid-out rack counts as "on the rack" (no tray); closing axis parallel to the face.
- Into a jar or blender: carry at rim + 0.075, release 0.06 m above the rim centre. Under a microwave or shelf,
  leave sideways, not up (a hand-down wrist sits 0.21-0.25 m above the TCP).

## Failure modes (episodes ended)
- 4: item knocked over or dropped out of reach (unramped turn, base turn with the arm out, joint-space retreat, a
  swing to the carry pose). 1: an item near the opening width pushed away by straddles. 1: repeated contact while
  inserting into a cabinet without a clearance check.
