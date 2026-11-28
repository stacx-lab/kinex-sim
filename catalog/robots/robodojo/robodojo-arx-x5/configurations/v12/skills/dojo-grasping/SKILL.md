---
name: dojo-grasping
description: Load before any grasp, carry, release, hang or handover. Picking, holding, carrying, placing, hanging and handing over objects with the ARX X5 parallel grippers via kinex.lib.dojo (pick, place, transit, grip, side_R, lean_R, reading_for) - grasp height, yaw and pitch, the grip-reading checks that prevent drops, carries without wrist swings, edge vs face pinches, cloth and thin parts, release height, handover.
---
# Grasp, carry, place, hang, hand over

## Gripper facts (verified across many episodes)
- Opening command 0..1 (`D.grip(side, value)`); 1 ≈ 8.8 cm between the pads. Closed on nothing it reads
  `D.GRIP_EMPTY` (0.185). Holding width w it reads `D.reading_for(w)` = 0.185 + w/0.108;
  `D.held_width(reading)` inverts it.
- `held` = closed command and a reading clearly above 0.185: something keeps the fingers apart, not
  necessarily the object between them (fingers jammed on an edge read 0.89 with nothing held; readings
  above 0.95 count as open; an edge pinch read 0.31 where reading_for(width) was 0.44 and slipped). Thin sheets (cloth) read 0.185 while held: judge those by the wrist image.
- Closing settles in ≤0.45 s (up to 0.8 s when the fingers keep moving); opening 0.3 s.
  `grip(..., wait_s=0)` only sends. Commands are remembered across the programs of an episode.
- The fingertips reach ~3 mm past the TCP.

## The grip reading decides (the top cause of lost episodes: dojo-playbook)
- Close with `await D.grip(side, 0.0, expect=width)` (or `D.pick(..., expect=width)`): it reports
  `in_band` and arms a gate, remembered across the programs of the episode (`D.look()` shows it) —
  `D.execute`, `D.move_to`, `D.move_joints`, `D.transit` and `D.place` then refuse to move that arm while
  its reading is out of band (`check_grip=False` to set the object down; a command ≥0.5 or more than 0.05
  above the previous one disarms it; `D.reset` is never refused by the gate — registered keep-out boxes near the way home can refuse it:
  `D.reset(allow=(names,))` or `D.keep_out(drop=...)` first). Before lifting further, before a carry and before any
  handover release, the reading must match `D.reading_for(width)` (±0.06, the gate's default band). Out of band = wrong part of the object, an edge or a
  corner: put it down and regrasp. Every drop after a handover or a fast carry followed an out-of-band
  reading that was not acted on (0.368 vs 0.27, 0.314 vs 0.444, 0.43 vs 0.54, 0.566 vs 0.446). An
  in-band reading is necessary, not sufficient: a heavy-headed tool pinched 0.75 cm farther from its
  centre of mass and carried 7 cm up across a wall dropped 4 of 4 times with the gate armed and in band
  (a slow slip 0.424 → 0.388 gave no warning); pinched nearer its centre of mass and carried 11 cm up in
  one slow straight line it held and seated (1/1).
- Re-read after the first 3 cm (`D.pick` does) and on arrival: below `reading_for(width)` − 0.04 (or
  ≤0.197) after that lift = set it down and regrasp (caught 11 of 11 recorded lift failures, 1 false
  alarm); a falling reading during the carry preceded drops (≥3) but is no reliable stop rule (one part
  drifted and held): slow down and carry lower over open table rather than abort. Thin parts (≤1 cm) read ~+0.04 at the close
  and settle after the lift; round parts grasped off their widest chord read low (use the chord at the
  grasp as the width); cloth reads 0.185 while held (no gate for cloth). A reading clearly BELOW the
  expected width at the close means the pads sit on a lower chord or edge (a wrench pinched 4.5 mm
  above the table read 0.254 for 0.315 and slipped out 5/5): open, move the contact to the part's
  mid-thickness (+3 mm), re-close (then 0.312, held through every stage). ±0.06 at the close: 34 of 37
  held grasps in band, 13 of 19 drops out of band; the rest came from fast carries or grasps off the
  centre of mass.

## Top-down pick (most tasks; ~2–3.5 s sim from home for pick + lift)
```python
await D.move_to(side, [x, y, z_top + 0.10], yaw=yaw)              # hover; then re-centre from the wrist
fp = await D.wrist_locate(side, lambda rgb: D.color_mask(rgb, hue), z_top)   # square=True for cubes
r = await D.pick(side, [*fp["center"][:2], z_grasp], yaw=fp["yaw"] + math.pi / 2,
                 approach=z_top + 0.10 - z_grasp, expect=width)      # stops after 3 cm if out of band
ok = r["ok"]
```
- Close across two flat faces of the narrow dimension (long axis + π/2; squares: `rect_on_plane` yaw).
  Edge or rim pinches of flat tools rolled or slipped (a wrench lost 4 of 4 times by its edge; held by
  its faces). Grasp at the centre of mass (find it from the footprint: heavy heads shift it toward the
  head); heavy-headed tools pinched near the head pivoted (3/3). Carry with the held part's lowest
  point well above every wall it crosses (register the walls with `D.keep_out` and the part as `held=`).
- TCP height: middle of the squeezed part, as high as the part allows and never below table + 4 mm
  (the fingertips reach the table there: a flat key needed it; fingertips dragged on the table under
  rings at + 6 mm and held them at + 11 mm);
  parts taller than ~3 cm at least 1.5 cm below their top.
- At the edge of reach lean the approach away from the base: `D.lean_R(side, p, yaw, 0.2–0.3)`.
- `D.pick` stops without closing when the descent stalls > 5 mm above the target (re-measure); a stall
  within 5 mm (fingertips on the table) backs off 4 mm and closes (stub-checked; every recorded success
  built its grasps from ik → plan_joint/plan_line → execute + grip(expect=), dojo-motion).
- Head-only targets were fine for round or flat parts in plain view (9/9); re-centre from the wrist
  when the part is small, partly hidden or near neighbours (wrist re-centred grasps closed 9/9).
- Star or irregular parts: close along a line through two opposite tips/flats, measured in the wrist image.
- Cloth: straight down, open, closing axis along the edge normal, 1.5 cm inside the edge, TCP ~1 cm
  above the table; if the reading stays > 0.9 after closing (fingers on the table), rise 4 mm and close.

- Open before the descent (in the hover move or with `grips=`), never during it (opening fingers
  knocked a standing coin over), and only as wide as needed: opening ≈ `D.reading_for(width + 0.01–0.02)`;
  each pad sits ≈ opening × 4.4 cm off the TCP — check both pads against rims, walls and neighbours
  (12 tasks used 0.35–0.85).
- A close reading ≥ ~0.88 on a solid part = fingertips on the table or an edge, even if `held` says
  True: rise 4 mm and close again (2/2). Fingertips dragged or jammed at TCP table + 6–7.5 mm in 4 tasks;
  + 8–11 mm held; go lower only for parts thinner than ~1 cm, with a measured table height.
- After a firm close `D.held_width(reading)` measures the gripped size (a cube 3.4 cm): use it as the
  stacking height and as `expect=` after a handover (4 tasks).
- A close scheduled inside the descent's execute (`grips={side: [(t_arrive, 0.0)]}`) saved 0.3–0.5 s per grasp
  (3 tasks) but also fires when the descent stalls (one closed on nothing 1.15 cm high): use it only
  where the descent cannot stall.

## Side grasp (cups, bottles, mugs, tall or round objects)
- `R = D.side_R(heading, pitch)`; pre-grasp at p − 0.085·R[:, 0] (R[:, 0] is the approach), open,
  straight line in, close;
  `flip=False` everywhere. Level works far out; near the base pitch 30–35°. Bottles: the neck, level.

- Hollow containers (bowls, mugs, boxes): pinch the wall top-down with the closing axis across it, TCP
  on the wall 1.2–1.4 cm below the rim (at 1 cm a bowl pivoted 25–30°); such pinches read 0.20–0.24, just
  above empty — grip with expect = wall thickness; place or nest with the same offset (3 tasks).

## Carry
- Rise straight up first, then turn and cross high, then descend straight (`D.transit`). Staged carries
  with a reading check after each stage (lift → rise while turning upright → cross at constant
  orientation → lower) placed 4/4 eggs where one-shot carries lost them.
- Slow down for edge, off-centre, heavy-headed or out-of-band grips: drops followed a 90° wrist turn in
  1.6 s, a 2 rad swing toward a handover, a 37° turn in a fast carry, and an orientation change while
  lifting out of a rack. Centred in-band face grips survived full speed (fast turns and pours in 6
  tasks). Turn the wrist before lifting (over the source) or slowly, high and away from obstacles.
- Keep the idle arm out of the carry path (a parked arm over the target was hit by the carry).
- Lifting out of a tight row near the reach ceiling: slide the part 10–15 cm along its own plane toward
  the row's open side (the side nearer the arm's base) while rising, then lift (2/2 in one episode,
  neighbours untouched; a straight lift had no IK).
- Coins and thin discs standing in a holder: pinch the rim with the closing axis along the disc face,
  TCP ~5 mm above the disc centre (rim pinches held 3 of 4; one read 0.432 for 0.444 expected and held
  through the lift and insertion).

## Place and release
- Target TCP = support top + (grasp TCP height − object bottom) + 3–6 mm: release low. Pens released 4–6
  cm above a holder floor leaned and fell out; size the spot for the object's width (a 3 cm part hit the
  rim). Measure the new top before each layer when stacking.
- Open fully (1.0) unless a neighbour is within reach of the fingers (then only as wide as the
  neighbours allow, e.g. 0.85); a partial 0.6 opening dragged a released loop with it.
- Retreat straight up (or along −approach) before any sideways move. Into a holder or slot: open to
  1.0, back out ~3 cm along −approach while rising ~2 cm, then rise — every part released that way
  stayed (4/4 pens, tubes), while straight lifts after a release dragged a turned pen out (2/2) and a
  half-open (0.5) release dragged one too.
- Drops into a container: release over the opening from a side pose pitched ~10° (8/8 landed).
- The place pose is the grasp moved rigidly with the object: TCP = c_goal + Rz(Δψ)·(TCP_grasp − c_now),
  R = Rz(Δψ)·R_grasp, z = grasp z + 3–6 mm (9 tasks); a part that hangs or pivots in the grip: measure it
  in hand and shift by (goal − measured part) (a figurine hung 1.3–1.7 cm off).
- A part longer than the container is deep: turn its axis along the container's longest interior
  dimension before release, predicted as R_release·R_graspᵀ·(axis at the grasp); centre the PART, not the
  TCP (pens across a basket leaned on the rim; a toothbrush fitted lengthwise with 7 mm to spare).

## Hang on a hook or cradle (mugs 3/3; a headband held on the first try 11 of 19)
- Measure the hole or loop in hand (the other arm's camera via `D.look_at` plus the head camera: a
  feature on the loop's far side, its epipolar line, `D.triangulate`) — a hang aimed from a model of
  how the loop sits in the grip left it in front of the hook with a normal reading and no lag (1 task,
  3/3 after measuring); turn it to the hook's axis in the air (corrections while touching slipped it),
  then start 5 cm before the tip, slide along it (~10 cm in 1 s), check no lag, lower onto the support,
  then BEFORE opening look with a camera AFTER the lower: the part must hang on the support (it hides
  the support's top, nothing else moved); an image taken before lowering looked right and fooled 3 of
  3. The grip reading cannot decide it: a change ≥ 0.05 / lag ≥ 0.008 rad separated 6 lowers, then was
  wrong on 3 of 4 (read contact and the band fell; read none and it held). Measure a loop's INSIDE
  edges in hand and aim the hook at the middle of the opening (a fixed offset hit one leg). Open in
  place, then retreat straight back from the hook. Open (0.7–1.0), back out along the hook before moving sideways.
  Never release when the slide stalled.

## Handover (mid-air 4 of 7 — all 4 with the receiver on a part away from the giver's fingers; table 6/6)
- Through the table is simplest: set the object down upright where both arms reach, retreat; the
  receiver re-measures with its wrist camera and grasps.
- Mid-air: the giver holds one part (the ends, one end), the receiver approaches from its own side
  (45° below horizontal worked 3/3) and closes across the thickness on a part away from the giver's
  pads (mid-length, the free end); its reading must be IN BAND (not just > empty) before the giver opens;
  then the giver opens fully and both retreat. `D.execute(..., min_gap=0)` only for the final approach.
  All 3 failures closed on an edge or out of band and the giver opened anyway.
