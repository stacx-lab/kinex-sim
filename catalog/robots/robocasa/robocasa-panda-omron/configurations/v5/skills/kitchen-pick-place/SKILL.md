---
name: kitchen-pick-place
description: Grasp, carry and place kitchen objects with the PandaOmron - where to grip (centre height, 35-65 % of tall items, distance from centre on long items, chords, hole pinches, trays, tilted flat items), top-down, rim and side/shelf grasps, carrying without drops (round items pitched 20-25 and rolled, tuck, 3-value carry helpers, turns in place, hold checks clear of surfaces), placing on counters, into fridges, freezers, shelves, drawers, sinks, microwaves, jars and bowls, releasing only on confirmed support, and the 0.3 m retreat.
---
# Pick and place

## Facts (verified over several tasks)
- Drops lose the most episodes; floor and freezer wells are unreachable. 'Slipping' preceded 2 of 66 drops: only the grip
  prevents. Half came from WHERE it was gripped; the rest: unrolled round items, fast legs, turns, sweeps, early releases.
- Friction grasps, ~8 cm opening; fingertips 1.3 cm beyond the TCP, palm ~4 cm above it; hand ~0.2 m wide along the
  closing axis, wrist links 6-8 cm thick. Re-measure from `K.view_from_above` (use its cloud: fingers removed).

## Where to grip (dropped vs held)
- Small round items: TCP at centre height (support + top) / 2 within 5 mm; side grasps line in to centre + 0.6-1.0 cm.
  Grips 0.7-2.2 cm above or below the centre fell in 6 tasks.
- Tall items (bottles, cartons, cruets, boxes): side grasp on the body at 35-65 % of the height; 24-27 % (2 tasks) and
  side neck grips (2) fell, 38-50 % held. Seen once: a top-down neck pinch, cap pressed into the palm, held 4/4.
- Long items (drumsticks, butter, kebabs, tongs, steaks): straddle the centre of mass; end, bone-tip, one-arm-of-a-C and
  2 cm-from-the-end grips fell in 5 tasks, mostly in turns. Wider than the gripper: 1 cm slice widths along the long axis;
  a chord <= 6.5 cm within 2-3 cm of the centre held (3 tasks), 3.7 cm off or diagonal chords fell (2).
- A descent that stopped > 5 mm short along the approach: lift 2-3 cm, re-measure, re-centre, descend again (closes
  7-24 mm high fell or hit air in 7 tasks; some held - a retry costs ~4 s, a drop the episode). `K.pick(...,
  max_short=0.005)` refuses such a close; by default it refuses only misses > 3.5 cm. A stop matching the pre-pose
  error/sag without contact is an offset: re-target by it.
- Re-open fully before every attempt (it may start half-open). Held px 25-30 % below the first grasp or sibling items =
  weak grip (a fingertip re-grip at 82 % slid out): set down, re-grip.
- Close across the narrowest section (width every 10 deg), ideally <= 6.5 cm (within ~1 cm of the opening items were
  pushed away or wedged). Cupcakes: `K.grip(0.6)` at wrapper height. Flat utensils: TCP at the measured handle top - ~5 mm
  (support-relative offsets missed), across the handle 1.5-3.5 cm past the neck. Seen once each: a ring wider than the
  gripper - one open finger in the hole, close radially along the carry, lift straight up to release; a flat item tilted
  on a rim - closing axis tilted with its top (`K.surface_tilt`), approach along its normal.
- Trays, sheets: a pinch of one wall pivots them (19 deg in a 7 cm lift); drag to overhang the support <= 6-7 cm, clamp the
  plate itself, closing vertical, >= 3 cm deep; lift by the torso, arm fixed. Never re-orient a held tray by a joint move
  or push it in by the base (both dropped it): slide it in by an arm line.

## Grasp recipes
- Top-down: open, hover 0.08-0.10 m, re-measure, closing axis across the narrow side (beside a tall fixture or wall: along
  it, tilted 15-35 deg away, `K.rot_axes` + `K.clearance`), straight descent, close 0.6 s, lift 3 cm, check, then up to
  0.15. `K.pick` pre-poses by a joint move (2.2-3.5 rad wrist flips near items): pass `P=cloud` (or `max_jump=` without a cloud).
- Side/shelf: pitch by planned clearance to lip and ceiling (45-60 held, 45-50 in 3 tasks; 35 lost items in 2); joint
  pre-pose 0.10-0.12 m out, one checked line in, close 0.7-0.8 s, lift 3-3.5 cm, back out straight before any torso move.
- Rim pinch: TCP = centre + (r_outer - 0.007), z = rim - 0.02..0.04, hand down, closing radial, on the rim facing the
  destination so fingers close ALONG the carry (2 held; across, 1 fell); under an overhang or in a low cavity forward-down
  at pitch 45-55 (2 tasks). Light bowls swing up to 45 deg: measure the hang (TCP - bottom).

## Carry
- Round items, before ANY base move: slow straight line to `K.rot_forward(20..25)`, then `K.roll_for_carry()` (lines first:
  after the roll straight lines may break posture). Rolled at 20-25 held (2 tasks), unrolled at 40-60 fell (4), rolled at 30 fell once.
- After the lift: `K.points_near` = 0 at its spot (fresh cloud), centred in the wrist image, then `ref = await
  K.held_pixels()` with the wrist camera >= 0.2 m clear of surfaces (they inflate it 1.6-2.4x); take it after the roll
  and tuck, then keep THIS ref for all checks (per-call refs hid a 45 % fall). Tuck before any base move, same rotation: `K.tuck(y=0)` (TCP x 0.35-0.45, z 1.15-1.30,
  first that plans); an off-centre hand flung butter in a turn, a high one lost a squash. Torso still during legs (2 drops).
- `odom, status, px = await K.carry_to(x, y, yaw, ref_px=ref)` / `K.carry_turn(dyaw, ref_px=ref)`: THREE values (2-value
  unpacking crashed in 42 tasks). Keep the 0.3/0.2 defaults (0.35-0.45 dropped items in 5 tasks). Turns were the worst legs
  (6 drops in carry_turn): prefer constant-heading back/strafe legs; a yaw change > 0.35 rad turns in place first - only
  >= 0.35 m off counters and past open doors' free edges. Split long legs; never survey or search while holding.
- 'slipping' (px < 75 % of ref) or a steady fall of > 10 %: set it down nearby, re-grasp. 'dropped': look at once. 'stalled': contact - stop and
  look, never re-command blindly (jolts dropped items in 2 tasks). Prefer an arm swing, base still (`K.reach_options`).

## Placing
- Counter, board, tray: >= 0.15 m behind edges (0.10-0.16 counted in 3 tasks; edge: `K.surface_z` +- 1 cm, `K.near_edge`);
  lower to contact (commanded hang - 1 cm: this expected landing stall is fine, `K.hold()`, open); round items: support + r + ~1 cm, pitch >= 35.
- Plates: <= 7 cm from the centre, beside a neighbour `K.grip(-0.3..-0.6)`; trays: >= 11 cm apart; bowls: bottom <= 2.5 cm
  over the rim, 3.5-5 cm off centre; jar, glass: carry at rim + 0.075-0.095, release 6-9 cm above (long thin: upright, 4).
- Fridge, freezer, shelf: add synthetic points (`K.slab(corner, edge1, edge2)`) for what torso cameras miss (door
  strips, open-door bins, shelf lips from the interior front plane, the top-front lip under the ceiling) and the held item (long: a segment); joint pre-pose out,
  ONE straight line in (`K.move_path(..., P=P)`, `plan_only=True` first: read ok, it never raises), grasp rotation kept;
  unplanned joint moves near open doors hit bins (6 tasks). >= 0.05 m past the front, lower to contact, open.
- Under an overhang: hand-down TCP >= 0.30 m below the underside, leave along -approach, then up. Microwave: links under
  the open door; `K.rot_forward(15)` (a mug needed 30, twice); centre >= 0.12 m inside. Toaster oven: the slid-out rack counts (seen once).
- Drawer: drop 2.5-7 cm above the front's top, below the counter edge (`K.face_png(view="side")`); items in it under the
  overhang: pull it further first (kitchen-doors-drawers). Sink: 5 cm grid of median z = floor, rack, free cells; on a rack
  or leaning (centre < r + 4.5 cm from a wall) is not "in"; drop under the rim over the deep part (rim-held 2-5 cm up).

## Release and retreat
- Release only on confirmed support: after a stall `K.hold()`, look, open only with the bottom on the support well inside
  its edge (opening after a stalled insert or lowering lost items in 5 tasks; never on a "stall" line), else keep the grip,
  back out, re-plan. Then lift 5 cm, look (twists freed no wedged item in 9 tries).
- Success fired from contact while gripped to ~0.35 m of hand travel (jars, glasses, drawers, bowls up to 1.7 s after release), often in
  `K.retreat()` (opens, moves >= 0.3 m) or the 1 s wait after it, both inside the episode-end try/except. `up_first=True`
  with a finger in a rim, hole or wall (a sideways pull dragged a dish off a shelf); basin `back=0`; `up=0` under a shelf.
