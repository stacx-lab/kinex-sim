---
name: dojo-pouring
description: Pouring from a held container on the RoboDojo station (balls from a cup into a vase, liquid from a bottle into a cup) - locating the receiving rim and the pouring lip/mouth, a side grasp that keeps the wrist free, tilting about the lip with dojo.plan_tilt, clearance and timing that worked, coming upright and putting down.
---
# Pouring

## Facts (two tasks, solved first try each)
- Rims and mouths must be triangulated: the head camera alone put a vase rim 3 cm off and a bottle
  mouth 2.3 cm low (the coloured lip ring is not the mouth plane); head + a wrist view (the other arm
  turned only at joint5, or the pouring arm's own pre-grasp view) gave 0.1–4 mm.
- A pale interior marks a mouth better than its lip ring; a rim ellipse's centre is a distinct point.
- Grasp from the side so the wrist can roll the container: cups by the body pitched ~30° (near the
  arm's base), bottles by the neck level from the side, every IK call flip=False (a flipped pre-grasp
  spun the open fingers into the cup and pushed it 6 cm).
- Pour by tilting about the lip/mouth (it stays put while the container turns), not about the TCP.
  Worked: lip 1.7–5 cm above the receiving rim and up to 2 cm short of its centre; tilt 0 → ~70° (0.6
  s) → 100° (1.2 s) → 140° (0.5 s), hold 0.4–0.8 s until the flow stops, then the reverse keys over
  ~1.3–2 s with a 1.5 cm lift. Contents went in completely (7/7 balls; liquid settled in the cup).
- The verifier fired while the container was coming back upright: no put-down was needed for the
  liquid; the balls task needed it upright and released.

## Procedure
1. Measure the container (side silhouette, `D.circle_fit` of rim edge points) and the receiving rim
   (triangulate the rim centre head + wrist). Choose the tilt axis horizontal, perpendicular to the
   line from the container to the receiver (heading + 90°).
2. Before grasping, plan the whole tilt offline (`D.plan_tilt` from the would-be grasp joints, zero
   sim time): a 30° pitched grasp worked in one layout but could not reach 140° in others; a level grasp
   approaching along the tilt axis reached it in offline checks. Then side grasp (dojo-grasping):
   pre-grasp 8–9 cm back, straight in 0.6 s, close, check the reading against `D.reading_for(width)`.
3. Lift 3–5 cm, carry upright and high until the lip is above the pouring point (`D.transit`).
4. `plan = D.plan_tilt(side, q, lip_xyz, axis, [(0.6, a1), (1.8, a2), (2.3, a3)])` (radians, e.g.
   `math.radians(70)`; relative to the current pose), check
   that the container body stays clear of the receiver (sample its rim and base points through `D.fk`
   of plan samples; `D.clear_of` sees only the gripper) and that the angle sign turns the opening toward
   the receiver, execute; `D.hold` the last pose; then a new `D.plan_tilt` from the measured joints
   back to upright: angles ending at −a3 (e.g. `[(0.5, a2 - a3), (1.7, a1 - a3), (2.3, -a3)]`), small lift.
5. If the task wants it back: carry to a free spot, place, open, retreat, reset.
