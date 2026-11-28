---
name: kitchen-pick-place
description: Grasp, carry and place kitchen objects with the PandaOmron - where to grip (centre height, 35-65 % of tall items, distance from centre on long items, chords, ring holes, trays, tilted flat items), top-down, rim and side/shelf grasps, carrying without drops (round items pitched 20-25, rolled and placed rolled, pull straight back then tuck at the current y, 3-value carry helpers, turns, hold checks), placing on counters, into fridges, freezers, shelves, cabinets, drawers, sinks, microwaves, jars and bowls, releasing only on a confirmed landing (K.place_down), and the 0.3 m retreat.
---
# Pick and place
## Where to grip (drops ended 70 of 169 lost episodes, mostly by WHERE it was gripped)
- Friction grasps, ~8 cm opening, fingertips 1.3 cm past the TCP; arm moves shove the base: fresh `K.odom()` before lines.
- Small round items: TCP at centre height (support + top) / 2 within 5 mm; side grasps line in to centre + 0.8-1.2 cm (0.7
  crept out, 0.8-1.2 held 3). Grips 0.6-2.2 cm above or below the centre fell in 7 tasks (6-9 mm above a long loaf: 2 drops).
- Tall items (bottles, cartons, cruets, boxes, cans): side grasp at 35-65 % of the height; 24-27 % (2 tasks) and side neck
  grips (2) fell. A top-down neck pinch, cap in the palm, held 6/6 (2 tasks) (seen once: it forced a lying shelf insert).
- Long items (drumsticks, butter, kebabs, tongs, steaks, loaves): straddle the centre of mass; end, bone-tip, one-arm-of-a-C
  and 2 cm-from-the-end grips fell in 5 tasks, mostly in turns. Wider than the gripper (flat items too): 1 cm slices along the
  long axis; a chord <= 6.5 cm within 2.5 cm of the area centroid held (4 tasks); 3.7 cm off, diagonal or 7 cm chords
  fell (3). Rings: one open finger in the hole, close radially along the carry (4/4, 2 tasks; chords squeezed them out).
- `K.pick` prints where the descent stopped (stop, short_m): hang = stop z - item bottom. Pass `max_short=0.01` (0.005
  refused good grasps 5 mm short from arm lag), not on cap/neck pinches (kitchen-lids). > 1 cm short: lift 2-3 cm,
  re-measure, re-centre, retry (closes 7-24 mm high fell or hit air in 7 tasks; ~4 s); max_miss refuses misses > 3.5 cm.
- Re-open fully before every attempt. Held px 25-30 % below the first grasp or siblings = weak (re-grips at 68-82 % slid
  out): re-grip. Soft items: side grasp pitch ~45, grip ~0.6. Flat utensils: TCP at handle top - ~5 mm, across past the neck.
- Trays, sheets: drag to overhang >= grasp depth (3 cm) + finger room, centre of mass still supported (2 tasks); clamp
  the plate, closing vertical, >= 3 cm deep; lift by the torso; no joint-move re-orients or base pushes (dropped): arm lines.
## Grasp recipes
- Top-down: open, hover 0.08-0.10 m, re-measure, closing axis across the narrow side (beside a tall fixture or wall: along
  it, tilted 15-35 deg away, `K.rot_axes` + `K.clearance`), straight descent, close 0.6 s, lift 3 cm, check, then up to
  0.15. `K.pick` pre-poses by a joint move (2.2-3.5 rad wrist flips near items): pass `P=cloud` (or `max_jump=`).
- Side/shelf: pitch by planned clearance to lip and ceiling. Upright cans, bottles, cups: pitch 10-25, closing horizontal
  (10/10 held upright, 2 tasks). Round items: pitch 35-50, then re-pitch 20-25 + roll (35 unrolled lost items in 2 tasks,
  35 + roll held in 2); roll is for ROUND items only (seen once: re-pitch + roll dropped a wedge). Joint pre-pose
  0.10-0.12 m out, one checked line in, close 0.7-0.8 s, lift 3-3.5 cm.
- Mug handles: see the handle between the fingers in the wrist image before closing (9 blind handle pinches from torso
  depth closed beside it, 2 episodes). Seen once: drinkware wider than the opening held by a pinch on one rim wall, hand
  tilted ~55 deg down, closing axis in the vertical plane (side/chord grasps pushed it away).
- Rim pinch: TCP = centre + (r_outer - 0.007), z = rim - 0.02..0.045, closing radial, on the rim facing the destination so
  fingers close ALONG the carry; pitch by planned clearance. Bowls sag or swing, unseen by held_pixels: kitchen-lids.
## Carry
- Round items, before ANY base move: slow line to `K.rot_forward(20..25)`, then `K.roll_for_carry()` (after the roll straight
  lines may break posture). Rolled 20-25 held (4 tasks), unrolled 40-60 fell (4); keep it ROLLED: un-rolling dropped 2 (2).
- Leave a shelf/fridge/cabinet by a straight pull back along -approach past its front, then `K.tuck()` at the current y
  (TCP x 0.35-0.45, z 1.15-1.30; `K.tuck(y=0)` dropped 2); stalled tucks returned normally (2): check TCP and px.
- Then the pick spot's `K.points_near` band reads left (0-20: kitchen-perception) and the wrist image shows the item
  centred: `ref = await K.held_pixels()`, camera >= 0.2 m clear of surfaces; keep THIS ref (one taken after a drop checks
  nothing). Thin fingertip items read ~740 like an empty hand: carry checks judge only the ratio: use the wrist image.
- `odom, status, px = await K.carry_to(x, y, yaw, ref_px=ref)` / `K.carry_turn(dyaw, ref_px=ref)`: THREE values,
  'arrived' when fine; keep the 0.3/0.2 defaults (faster legs dropped items, 6 tasks). Loaded turns: ZERO for round or
  loosely held items, at most one quarter turn otherwise (kitchen-navigation). Grip as the place needs.
- Loaded joint moves: time by joint travel, <= ~1 rad/s (a fixed short time flipped the IK branch at ~3.4 rad/s, flung
  the item; a 3.28 rad `K.arm_to` flip dropped a bowl). Never base-drive a < 1 cm item in a fingertip grip (3 of 4 fell).
- 'slipping' (< 75 % of ref) or a steady rise > 20 % (preceded a pivot drop and a pressed dish): set it down, re-grasp;
  seen once: an outer-lip bowl pinch decayed steadily to 82 % then fell. Handle-held items pivot to a steady 25-65 % lower
  reading, refs near a shelf gave false alarms: look first. 'dropped'/'stalled': stop and look, never re-command blindly.
## Placing
- Land: `st, gap = await K.place_down(support_z, hang, P=P)` lowers at ~0.04 m/s (correct=0) to support + hang - 1 cm,
  holds, opens only on a stop within ~1.5 cm ('landed'); 'unreachable' (no IK), 'no_support' keep the grip: back out,
  re-measure, re-plan. After 'short' (grip kept) LOOK (wrist/torso view, or the item's bottom vs the support in a fresh
  cloud): open only if it visibly stands on it (blind opens lost 2 items, hooked a mug on a finger); handle-held pitchers
  and mugs read 'short' 1.7-3.3 cm standing (opening won, 3 cases); drooped bowls and tilted loaves read 'short' too:
  level them first, never open drooping. 'landed' is no support detector (free air past a frame, empty hand, lip steps:
  kitchen-playbook); with P (fresh robot-free cloud) no support = ('no_support', n), unmoved; 'landed' with P kept items
  (2 tasks). Hang = stop z - item bottom AT THE GRASP, also rolled side grasps (they stop ~r + 3.5 cm, not r).
- Counters: >= 0.15 m behind edges (`K.surface_z` +- 1 cm, `K.near_edge`); trays, boards, basins: 7-12 cm counted. Plates:
  <= 7 cm from the centre, beside a neighbour `K.grip(-0.3..-0.6)`, >= 6 cm from an item already on it (seen once: 4.9 cm
  landed ON it); "next to X": relations vary, see kitchen-playbook; trays >= 11 cm apart; bowls: bottom <= 2.5 cm over the
  rim, 3.5-5 cm off centre; jar, glass: carry at rim + 0.075-0.095, release 6-9 cm above (pan: rolled from rim + 0.10-0.14; long thin: upright).
- Fridge, freezer, shelf, cabinet: add `K.slab(corner, edge1, edge2)` points for what torso cameras miss (door bins,
  dividers, shelf lips, the top-front frame) and the held item; plan >= 4 cm to them (0.9-3.5 cm still touched, 8 tasks):
  `qs, clear = await K.move_path(..., P=P, plan_only=True)` (a tuple, no 'ok'; IKFailed if unreachable), clear >= min_clear.
  Joint pre-pose out, ONE line in, >= 0.05 m past the true front, place_down(P=); stalled insert: never open. Seams: both doors.
- Into an enclosure (microwave cavity, cabinet): measure the opening's top edge and floor/lip in THIS episode (a height
  copied from a memo was wrong), then release with the item's centre >= ~10 cm past the front face (<= 5 cm in lost it
  5/5; 10-19 cm kept it 5/5, one task, opening measured in-episode in 2; seen once: 'short' ~2 cm there = resting on the
  turntable: looked, opened, kept); grip so the hand can enter (a pitch-60 rim pinch, hand outside, got 3-5 cm in). Back
  the base off before a door sweep passing near the arm (seen once: then shut in one swing). Seen once: a wall unit's
  bottom above the carried item: carry at torso 0 under it, raise the torso at the park. Microwave: links under the
  open door; `K.rot_forward(15)` (mugs 30); a pitch-45 hand top is ~0.15 m above the TCP. Under an overhang: kitchen-lids.
- Drawer: drop 2.5-7 cm above the front's top, below the counter edge (`K.face_png(view="side")`); items under the overhang:
  pull it further first (kitchen-doors-drawers). Sink: 5 cm grid of median z = floor, rack, free cells; on a rack or leaning
  (centre < r + 4.5 cm from a wall) is not "in"; drop under the rim over the deep part (rim-held 2-5 cm up).
## Release and retreat
- `K.move_path` prints ok:true on misses < 5 cm: judge the stop z. After opening, LOOK before any retreat leg.
- Wide grasps (5 episodes, 4 tasks): 6.8-8 cm chords (opening ~8 cm) stayed wedged in the open fingers at release (bread
  roll, potato, fish across its fins, steak x2): the lift flipped the item, a horizontal pull dragged it off the support;
  twists freed no wedged item (9). Item to set down: chord <= 6.5 cm (narrow axis; along a fish's body: clean releases).
- Registration: 0.3 m (`K.retreat` default) usually; a few registered only at ~0.38 m: extend to 0.4 m before varying goals
  (to 1.7 s after release). Flat first legs dragged items (3 tasks): a hand pointing down lifts 4 cm first; hand > 30 deg
  off vertical over a slidable item, or a finger in a rim/hole/handle: `K.retreat(up_first=True)`; basin `back=0`; shelf `up=0`.
