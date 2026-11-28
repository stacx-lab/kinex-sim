---
name: kitchen-pick-place
description: Grasp, carry and place kitchen objects with the PandaOmron - sizing a grasp to the 8 cm gripper, top-down, rim, side and shelf grasps (pitch by clearance), carrying without drops (ramped base, no turns near counters, no joint moves near standing objects), placing on counters, into cabinets, drawers, sinks, microwaves, toaster ovens, jars and bowls, hold checks and the 0.3 m retreat.
---
# Pick and place

## Facts (verified over several tasks)
- Drops ended 14 of 23 failed episodes; the floor is unreachable (IK misses by >= 0.25 m). Causes, often paired: grips
  off-centre, at a tip or end, or above/below the centre (9); fast legs (accel >= 0.4, vmax >= 0.5) or a high or
  extended hand (5); round items not rolled (2); a rim pinch closing across the carry (1); release near an edge (2).
- Friction grasps, ~8 cm opening. Fingertips 1.3 cm beyond the TCP, palm ~4 cm above it (a top-down hand reaches only
  ~5 cm below an item's top); hand body ~0.2 m wide along the closing axis, wrist links 6-8 cm thick. Re-measure from a
  close straight-on wrist view (`K.view_from_above`) before every grasp; round items: centre z = (support + top) / 2.
- Placements registered anywhere from the release itself to ~0.3 m of hand travel (about 20 tasks); drops into a jar,
  glass, blender jug, drawer or deep basin registered on landing (6 tasks), one cup drop only during the retreat.

## Grasps
- Centred and deep: fingers straddle the centre of mass at centre height (top-down TCP at centre height; side grasps
  line in to centre + 0.8-1.2 cm). Never carry a fingertip, tip, end, rim-edge or chord pinch: a wedge pinched 1.2 cm
  high or 2.6 cm off-centre, a drumstick by the bone tip, butter by one end, a fork by the handle end, a mug 2 cm
  off-centre all fell. If the wrist image after the lift shows such a grip, set the item down and re-grip.
- Tall items (boxes, bottles, cupcakes): side grasp at or below mid-height, bottles by the body (high grips pivoted).
- Width every 10 deg; close across the narrowest section, ideally <= 6.5 cm: sections within ~1 cm of the opening were
  pushed away or would not release; wider items held off-centre on a chord fell - pinch a rim, handle or knob instead.
- Soft items (cupcakes): side grasp at wrapper height, partial grip `K.grip(0.6)`; a full close wedged one for good.
- Top-down: open, hover 0.08-0.10 m, re-measure, closing axis across the narrow side (beside a tall fixture or wall:
  along it, approach tilted 15-35 deg away, `K.rot_axes` + `K.clearance`), straight descent, close 0.6 s, lift
  0.08-0.15 m. A descent stopping > 8 mm above its target landed a finger on the item or a neighbour: lift 2-3 cm,
  re-measure, re-centre - never close high (it wedged a cupcake, closed on air, gripped a dome top). `K.pick` refuses
  only misses > 3.5 cm and pre-poses by a joint move: try both closing signs (wrist swings up to 5 rad cost 11 s).
- Side grasp (shelf, cabinet, fridge): pitch by wrist clearance to lip and ceiling - where 35-45 deg slipped or put
  the housing on a low item, 55-60 held (2 tasks); add a slab at the measured lip (torso cameras miss lips and fridge
  ceilings). Pre-grasp 0.10-0.12 m back, line in, close 0.7 s, lift 3 cm, back out straight before lowering.
- Flat utensils: TCP at the measured handle top - ~5 mm (support + 0.013-0.03), across the handle 1.5-3.5 cm past neck.
- Rim pinch (bowls, cups, pots, jugs wider than the gripper): TCP = centre + (r_outer - 0.007), z = rim - 0.02..0.04,
  hand down, closing radial, on the rim facing the destination so the fingers close ALONG the carry (2 held; across, 1
  dropped). Light wide bowls swing up to 45 deg and spill; heavy pots tilt ~12 deg: measure the hang (TCP - bottom).

## Carry
- After the lift: item gone from its spot (`K.points_near` band = 0 on a fresh cloud) and centred in the wrist image;
  clear of surfaces take `ref = await K.held_pixels()` (torso-cloud bands alone misled in 3 tasks).
- Tuck before any base move, same hand rotation: one straight leg to TCP 0.24-0.40 m ahead, z 1.1-1.25 (optional
  helper `K.tuck()`; lower under wall cabinets). A hand held far out hit an appliance; a high one lost an item.
- Round items in a side grasp: pitch 30 down or less (level or up held best), `s = await K.roll_for_carry()` so a finger
  sits under the item; `K.roll_for_carry(-s)` above the place spot. Unrolled, two fruits fell.
- Base legs only by `K.carry_to(x, y, yaw, ref_px=ref)` / `K.carry_turn(dyaw, ref_px=ref)` (accel 0.2, vmax 0.3, wmax
  0.4; turn after backing >= 0.35 m off counters), constant heading where possible, on legs seen free. Status after
  every leg: 'slipping' - set the item down on the nearest surface and re-grasp (driving on with a lowered threshold
  lost a fruit); 'dropped' - look at once, it may lie within reach; 'stalled' - contact.
- Prefer an arm swing, base still (`K.reach_options(target, offsets=...)`); near standing objects straight lines only.

## Placing
- Counter, board, tray, plate: spot >= 0.2 m behind every edge (8 cm: a fruit rolled off; 0.13-0.16 m behind an island
  edge did not count); lower to contact (surface + hang + ~1 cm, accept the stall, `K.hold()`), open. Round items: TCP
  at support + r + ~1 cm, hand pitched >= 35 deg or down (let go 1-3 cm up from a 20-30 deg hand, they rolled).
- Plates: centres within ~7 cm of the plate centre (several items 4-7 cm out, spread); beside a neighbour open only
  partly (`K.grip(-0.3..-0.6)`). Boards, trays: >= 11 cm apart (8.5 cm with a partial open).
- Bowls, pans: release with the item's bottom within ~2.5 cm of the rim, items 3.5-5 cm either side of the centre. Jar,
  glass, blender: carry at rim + 0.075-0.095, release 6-9 cm above the fitted rim centre.
- Shelf (cabinet, fridge): keep the grasp pitch until release (a pitch change at the insert dragged a cup over); torso
  by IK; one checked straight line in (`K.move_path(..., P=P)`, > 2 cm), lower to contact, open, back straight out.
  Seen once: an item 1 cm inside the shelf front did not count - push it >= 0.1 m in.
- Under an overhang (microwave, wall cabinet, shelf, dispenser): a hand-down TCP stays >= 0.30 m below the underside
  (wrist top 0.26-0.30 m above the TCP); starting under one, first move straight down; leave along -approach, then up.
- Drawer under a counter: drop from 2.5-7 cm above the front's top, below the counter edge (`K.face_png(view="side")`).
- Sink: median z on a 5 cm grid gives floor, rack and free cells. A dish rack in the basin is not "in the sink" (2
  tasks), nor an item leaning on a wall (centre >= r + 4.5 cm from walls). Drop items from just under the rim over the
  deep part; rim-held containers release 2-5 cm above the floor. Keep >= 4 cm from an overhanging spout.
- Microwave: checked straight lines, all links under the open door's bottom edge; `K.rot_forward(15)`, line in, lower
  to 1 cm above the plate, open, back out horizontally. Toaster oven: the slid-out rack counts; closing axis along face.

## Release and retreat
- Check the release (lift 5 cm, look): shifts, twists and re-grips freed no wedged item in 9 tries - prevent wedges.
  Then `K.retreat()` (opens, moves >= 0.3 m; a hand pointing down backs off horizontally toward the robot; `up=0` under
  a microwave or shelf; seen once: `up_first=True` after a rim pinch) and wait 1 s, inside the episode-end try/except.
