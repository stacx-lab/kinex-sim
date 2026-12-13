---
name: kitchen-lids
description: Lids, hinged heads, pans, rim-hung bowls and ANY hand or carry under an overhead unit with the PandaOmron - load it whenever the hand works, lifts or carries under a wall cabinet, shelf or over-the-range microwave (pans on a stove, counter items or toasters under cabinets; 5 tasks broke these rules with it unloaded). Pot and pan lids (knob or bar grasp, park, re-seat, release, tilt check), blender jar lids (cap pinch off/on, K.surface_tilt, jam fixes), bottles held by the cap, kettles, stand-mixer heads, lifting/tilting/dumping/rotating/sliding a pan by its handle, bowls and dishes drooping in a rim pinch, stirring with a held utensil.
---
# Lids, hinged heads, pans and work under overhead units
## Under an over-the-range microwave or wall cabinet (wrist or link7 jammed in 15+ tasks)
- Measure it (torso cloud above work surface + 0.3 m, per 4 cm y band): underside = 2nd-pct z, front = 2nd-pct x, side
  faces too (an unmeasured side panel stopped a transfer twice); bands 15+ cm under their neighbours were junk (2 tasks:
  `K.face_png(..., view='side')`). `K.clearance` misses undersides (planned 0.8-5 cm touched, 6 tasks + 2 episodes): U = 2
  cm `K.slab` grids at each band's underside (front to 0.4 m back) and side faces; `K.clearance(qs, U, torso=h)[0]` >= 0.05
  on `qs, cl = await K.move_path(..., plan_only=True)` (tuple; IKFailed if unreachable).
- A start hand under it first moves alone straight down until TCP >= 0.30 m under it, 4 cm toward the robot (5 tasks); then
  straight lines only (joint moves and elbow-up wrist peeks swung link7 into it, 7 tasks); pass P to `K.view_from_above`.
- Hand-down, the wrist reaches 0.26-0.30 m above the TCP: TCP >= 0.30 m under it (0.24-0.27 m stalled lifts and `K.pick`
  pre-poses, 3 episodes: short pre), or tip the wrist TOWARD THE ROBOT: top-down tilted 15 deg (seen once: U 0.045 ->
  0.061), else plan_only `K.rot_forward(p, yaw)`, p = 60..40 by 5, first U >= 0.05 (2 tasks).
- Leave toward the robot or sideways by a planned path past the front, then up (straight-up lifts stalled, 2 tasks); lower
  torso + TCP before carry legs near it (`K.tuck(z=...)`; side stall, link7 hit, high-hand drop: 3 tasks). Contact (lag
  stays, TCP at one height, odom drifting): back out the way you came, never re-command; `K.retreat(up=0)`.
## Pot and pan lids (6 tasks, all solved)
- Order: lid off, park, items in, lid back; nothing registers until the lid is seated and the open hand ~0.24 m away
  (none at 0.16; fired at 0.24 in 2 tasks: legs >= 0.3 m). Knob goal: lid first, knob last (end mid-turn, 2 tasks).
- Measure under a unit from the torso cameras (a wrist view there was 2.3 cm off). Knob = top 8 mm band + `K.fit_circle`;
  TCP = knob top - 1.2 cm hand down, - 1.6 cm at `K.rot_forward(50, yaw)`, - 1.2 cm at 40; pre-pose 7 cm back, in at
  0.05 m/s, close 0.7-0.8 s, lift 3-8 cm. Bar (2 tasks) = points above the disc's top band, centre = mid of 2/98 % extents
  along/across its PCA axis; close across it, 15-35 deg off vertical leaning along the bar away from the robot
  (`K.rot_axes`), grip -0.3..0, TCP = bar top - 8 mm at 0.04 m/s, close 0.8 s, lift 3 cm; held = ring rose.
- Carry by translation only (same R to re-grasp; arm only if both ends reach), lid bottom >= 1.5 cm over rim and pot
  handles (they rise above the rim; 3 tasks). Park where nothing stands within lid radius + 2 cm: `K.place_down` (or down at
  0.02 m/s to support + hang + 0.5 cm (hang = grasp TCP - lid bottom), accept the stall, `K.hold()`, open). Rim (arm away): rim band in an annulus, median per 15-deg bin,
  `K.fit_circle`, refit |d - r| < 8 mm (3 tasks; plain fits locked on the handle, water/food bands gave half radii).
- Re-seat: same grasp over the rim centre minus the lid-to-TCP offset, lower at 0.015-0.02 m/s to the seated grasp
  height: a stop 4-11 mm above it = seated; higher = on rim/handle: lift, re-centre (`K.place_down(z_seat, 0, below=0,
  tol=0.012, speed=0.015)` without P checks this).
- Release: open 0.8 s; hand > 30 deg off vertical over a slidable item: `K.retreat(up_first=True)` (6 cm along -approach at
  rot_forward(40) dragged it 5 cm, 11 deg: no end; without it `K.retreat` lifts first only within ~45 deg); nearer vertical,
  3.5-8 cm along -approach (3 tasks). No end after a 0.3 m retreat: disc `K.fit_plane`, knob xy vs rim centre: 11 deg / 5 cm
  failed, 3.2-4.5 deg / <= 1.4 cm counted (2 tasks): re-grasp at `K.axis_rot(axis, np.radians(tilt_deg)) @ R`, lift 5 cm,
  rotate back, re-seat.
## Blender jar lids; bottles by the cap (8 tasks)
- Check jars for a lid (top band): 7 open, lid beside it; 1 lidded, unmentioned. ON = items in + lid seated + power last
  (seen once each: open jar, or an item missing: presses no end). Seen once: dragging a lid pushed it off the counter.
- Off: hand-down cap pinch, cap centre via `K.view_from_above(lid, 0.22)`, TCP = max(knob top - 1.3, disc top + 1.1-1.2 cm),
  0.03 m/s, close 0.9 s, lift 0.10; park beside the jar, off targets. Hand under its rim: open, 6 cm aside, then rise.
- On: carry 6-9 cm over the rim, lower over its centre at 0.015 m/s, correct=0 (seen once, 2 of 2: to rim + 4 cm, open at
  the stop: 0.1 deg; to the seated grasp height jammed 8-13 deg, 5 of 5). ~0.2 m up: `t = K.surface_tilt(P_wrist, rim_xy,
  r_rim + 0.01, rim_z - 0.01, rim_z + 0.08)`; need `t and t["tilt_deg"] < 1` or no count. Fix B (2 of 2): fingers along the tilt axis, lift 1-2 cm,
  6-10 mm low-side, lower, release; Fix A (2 of 4): closed fingers 2.5 cm inside the high edge (-t["n"]), 3.5 low + down.
- Bottles too wide to grip: top-down cap/neck pinch at cap top - 1.7..3 cm held 6 of 6 (2 tasks); the palm stops 1.4-3.6
  cm short on the cap: `K.pick(..., max_short=None, max_miss=0.05)` (max_short refused twice). Seen once: lidded pitcher: take the handle.
## Kettles, kettle lids, stand-mixer heads
- Kettle handles: bar top-down across its PCA axis, top - 1.5 cm; arched: level across the apex, top - 6 mm; bail under
  a hood: pitch 60, across its SVD axis, grip -0.3, TCP = grip median + 8 mm along the approach; hang sags the arm 4-19 cm
  (short correct=1 legs); placing fired at landing, gripped. Lid (2 tasks; hinge = standing lid's foot): clamp, rotate to
  85 deg, 2 cm down, on to 100, or hand-down arc + `K.press(correct=1, back=0)`; shut = hinge->edge depth < 1 cm.
  `K.press` refuses a pre-pose sweep > 2.5 rad (IKFailed, nothing moved): `K.arm_to` a checked `K.ik` pre-pose, press again.
- Mixer head (3 tasks): hinge = foot of its bowl-side face at the column top; `K.plan_arc` the park (unplanned 23 deg;
  planned 55-100). Closed hand on the outer face, `K.rotate_about(hinge, axis, a, 3-4 s, partial=True)` 15-20 deg past
  closed: hand down, keep_hand=True, correct=1, or along the swing, keep_hand=False, correct=0. Empty: 50 deg fired at 49;
  on contents it rested 6-9 deg open (2 episodes; head-top depth differs end to end): press the free end, tipped,
  correct=0, 0.03-0.04 m/s, 5-6 cm under the top. ON = items + dial + head last. Never carry over/under the raised head (4).
## Pans by the handle (9 tasks); stirring (2 tasks)
- Rim: low-saturation metal points + RANSAC circle (top-band fits locked on food or the backsplash, 3 tasks); liquid reads
  as a flat disc just under the rim, hiding sunk items (2 tasks). Handle = points beyond r + 1.5 cm just above the support
  (`K.objects_on` misses it; hue may match food); it rises above the rim: keep it in P for release plans.
- Grasp top-down across it (`K.rot_down(handle_yaw + pi/2)`) 2-4 cm outside the rim, TCP = handle top - 4-10 mm, or
  command top - 4.5 cm, correct=0, close once the palm stalls on it (`K.hold()`): level in 5 tasks (seen once: 5 cm out
  sagged 8 deg, px -15 %, held). Hinged 20-45 deg: 10-12 cm out at top - 1.1-1.5 cm, near the handle end (4 tasks).
- Lift 3-4 cm at 0.04 m/s in try/except EpisodeEnded: contents/rim must rise with the TCP; if it hinges, set down, re-grip
  closer and deeper. Seen once: a touched pan slid ~10 cm (re-measure).
- Flush cooktop/counter: sliding by that grip (move_path 0.12 m/s, max_err=None) counted as placing (3 of 3). Instruction
  verbs: a verb like tilt/shake fired at the end state of the motion it names - do the motion fully, then look.
- Dump: lift level, target straight ahead, tilt about the far rim (horizontal axis), `K.rotate_about`: 71 deg left food in
  a flared pan, ~90 real (108 commanded, 4 s) dumped it 7 cm off centre; `K.plan_arc` the full angle per base offset (j7
  stopped it at 71); hand-placed food never fired (4); tip only fully over the target (half over a rack: floor); return:
  lift, rotate back, open at grasp z.
- Stirring counts only with the utensil HELD, its head moving down INTO the contents: tilt 18 deg about the closing axis or
  3 circles r 3.5 cm inside, correct=0, in try/except. Level strokes on top, a static dip, a released utensil: never.
## Bowls, dishes, boxes hung from a rim pinch (droop; grasp numbers in kitchen-pick-place)
- Hand-down or forward-down (pitch 45-55) radial near-rim pinch at full depth (rim - 2.5..3 cm), roll 0: little tilt (7
  tasks). A descent stopping > 1 cm high (palm on the rim, pitched side pinch) leaves a 1-3 cm grip: hung 35-40 deg, swung
  70 or dropped on a jolt (3 tasks): set down, re-pinch deeper. Seen once: a 25 deg roll drooped to 80 deg, fell. Seen
  once: an outer-lip pinch decayed steadily to 82 % of ref (above the 75 % gate), then fell: re-grip at > 15 % decay.
- Droop grows in transit (1 -> 19.5 deg over 4 legs; 25 -> 70 after a tuck), `K.held_pixels` blind (3 tasks): tilt (rim tops
  + `K.fit_plane`) after the lift and before the place; > ~20 deg: re-grip on a counter. Tilted, it lands low edge first
  (3-4 cm early, `K.place_down` 'short'): never open drooping on a stall (5 tasks: tipped or fell); level it first.
