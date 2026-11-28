---
name: kitchen-pick-place
description: Grasp, carry and place kitchen objects with the PandaOmron - where to grip (centre height, 35-65 % of tall items, distance from centre on long items, chords, ring holes, trays, tilted flat items), top-down, rim and side/shelf grasps, carrying without drops (round items pitched 20-25, rolled and placed rolled, pull straight back then tuck at the current y, 3-value carry helpers, turns, hold checks), placing on counters, into fridges, freezers, shelves, cabinets, drawers, sinks, microwaves, jars and bowls, releasing only on a confirmed landing (K.place_down), and the 0.3 m retreat.
---
# Pick and place
## Facts (verified over several tasks)
- Drops lose the most episodes (70 of 169 ended; floor and freezer wells unreachable): mostly WHERE it was gripped.
- Friction grasps, ~8 cm opening, fingertips 1.3 cm past the TCP; arm moves shove the base: fresh `K.odom()` before lines.
## Where to grip (dropped vs held)
- Small round items: TCP at centre height (support + top) / 2 within 5 mm; side grasps line in to centre + 0.8-1.2 cm (0.7
  crept out, 0.8-1.2 held 3). Grips 0.6-2.2 cm above or below the centre fell in 7 tasks (6-9 mm above a long loaf: 2 drops).
- Tall items (bottles, cartons, cruets, boxes, cans): side grasp at 35-65 % of the height; 24-27 % (2 tasks) and side neck
  grips (2) fell. A top-down neck pinch, cap in the palm, held 6/6 (2 tasks) (seen once: it forced a lying shelf insert).
- Long items (drumsticks, butter, kebabs, tongs, steaks, loaves): straddle the centre of mass; end, bone-tip, one-arm-of-a-C
  and 2 cm-from-the-end grips fell in 5 tasks, mostly in turns. Wider than the gripper (flat items too): 1 cm slices along the
  long axis; a chord <= 6.5-6.9 cm within 2.5 cm of the area centroid held (4 tasks); 3.7 cm off, diagonal or 7 cm chords
  fell (3). Rings: one open finger in the hole, close radially along the carry (4/4, 2 tasks; chords squeezed them out).
- `K.pick` prints where the descent stopped (stop, short_m): hang for the landing = stop z - item bottom. Pass
  `max_short=0.01` (0.005 refused good grasps 5 mm short from arm lag). > 1 cm short: lift 2-3 cm, re-measure, re-centre,
  retry (closes 7-24 mm high fell or hit air in 7 tasks; a retry costs ~4 s). max_miss refuses misses > 3.5 cm.
- Re-open fully before every attempt. Held px 25-30 % below the first grasp or siblings = weak (re-grips at 68-82 % slid out):
  re-grip. Close across the narrowest section, <= 6.5 cm. Cupcakes: `K.grip(0.6)` at wrapper height. Flat utensils: TCP at
  the measured handle top - ~5 mm, across the handle past the neck.
- Trays, sheets: drag to overhang the support (8.8-11 cm worked, centre of mass on it, 2 tasks), clamp the plate, closing
  vertical, >= 3 cm deep; lift by the torso; never re-orient by a joint move or push by the base (dropped): arm lines.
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
- Then `K.points_near` = 0 at the pick spot, centred in the wrist image, `ref = await K.held_pixels()` with the camera >= 0.2 m
  clear of surfaces; keep THIS ref. Thin items at the fingertips read ~740 like an empty hand: with so small a ref the
  carry checks judge only the ratio (no absolute 'dropped'), a ref taken after a drop checks nothing: use the wrist image.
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
  re-measure, re-plan. After 'short' (grip kept) LOOK - wrist/torso view, or the item's bottom vs the support in a fresh
  cloud: open only if it visibly stands on the support, else back out and re-plan (blind opens lost 2 items, hooked a
  mug on a finger). Handle-held pitchers/mugs read 'short' 1.7-3.3 cm while standing on it (grasp-time hang off;
  opening there won, 3 cases); drooped bowls, tilted loaves rest 'short' too. 'landed' is no support detector (free air
  past a compartment frame, an empty hand, a cavity lip, a bowl astride a lip step): with P (a fresh robot-free cloud)
  no support at support_z returns ('no_support', n) unmoved (seen once: correct); 'landed' with P kept items on a shelf
  and a tray (2 tasks). Hang = stop z - item bottom AT THE GRASP, also rolled side grasps (they stop ~r + 3.5 cm, not r).
- Counter, board, tray: >= 0.15 m behind edges (`K.surface_z` +- 1 cm, `K.near_edge`). Plates: <= 7 cm from the centre,
  beside a neighbour `K.grip(-0.3..-0.6)`, >= 6 cm from an item already on it (seen once: 4.9 cm landed ON it); "next to
  X": on the same support touching X's plate/container rim, not on X's plate (seen once); trays >= 11 cm apart; bowls:
  bottom <= 2.5 cm over the rim, 3.5-5 cm off centre; jar, glass: carry at rim + 0.075-0.095, release 6-9 cm above (pan: rolled from rim + 0.10-0.14; long thin: upright).
- Fridge, freezer, shelf, cabinet: add `K.slab(corner, edge1, edge2)` points for what torso cameras miss (door bins,
  dividers, shelf lips, the top-front frame) and the held item; plan >= 4 cm to them (0.9-3.5 cm still touched, 8 tasks):
  `qs, clear = await K.move_path(..., P=P, plan_only=True)` (a tuple, no 'ok'; IKFailed if unreachable), clear >= min_clear.
  Joint pre-pose out, ONE line in, >= 0.05 m past the true front, place_down(P=); stalled insert: never open. Seams: both doors.
- Into an enclosure (microwave cavity, cabinet): measure the opening's top edge and floor/lip in THIS episode (a height
  copied from a memo was wrong), then release with the item's centre >= ~10 cm past the front face (<= 5 cm in lost it
  5/5, 10-17 cm kept it 3/3, one task); grip so the hand can enter (a pitch-60 rim pinch, hand outside, got 3-5 cm in).
  Microwave: links under the open door; `K.rot_forward(15)` (mugs 30); a pitch-45 hand top is ~0.15 m above the TCP.
  Under an overhang: hand-down TCP >= 0.30 m below the underside; leave toward the robot or sideways by a planned path.
- Drawer: drop 2.5-7 cm above the front's top, below the counter edge (`K.face_png(view="side")`); items under the overhang:
  pull it further first (kitchen-doors-drawers). Sink: 5 cm grid of median z = floor, rack, free cells; on a rack or leaning
  (centre < r + 4.5 cm from a wall) is not "in"; drop under the rim over the deep part (rim-held 2-5 cm up).
## Release and retreat
- ok:true prints on misses < 5 cm (`max_err=None`): judge the stop z. After release lift 5 cm, look (twists freed no wedged item, 9).
- Success fired while gripped to ~0.35 m of hand travel (up to 1.7 s after release), often in `K.retreat()` (opens, >= 0.3 m)
  or the 1 s wait, inside the episode-end try/except. Flat first legs dragged released items (3 tasks): a hand pointing down
  lifts 4 cm first; a pitched hand backs along -approach first (seen once it dragged a pitcher). Finger in a rim, hole
  or handle: `up_first=True`; basin `back=0`; under a shelf `up=0`.
