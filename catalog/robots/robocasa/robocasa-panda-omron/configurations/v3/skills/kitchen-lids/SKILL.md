---
name: kitchen-lids
description: Remove, put on and close lids and hinged heads with the PandaOmron - knob lids on blender jars (seating check with K.surface_tilt and two jam fixes), hinged kettle lids, stand-mixer heads (open by pushing into the free end, close with a keep-hand arc), and depth checks that a lid is really shut.
---
# Lids and hinged heads

## Facts (verified over several tasks)
- A lid that looks shut in the image can be 10-14 deg open: judge with depth (`K.surface_tilt` on the lid top, or a
  thin vertical slice through the hinge), never with the picture.
- A blender lid put back by its knob landed tilted 8-13 deg (jammed on the rim) in all five tasks that re-seated one;
  it counts only when seated (< 1 deg), and the blender's power button did nothing until then.
- Lifting a lid off and setting it down registered during the lift after opening the gripper: move the hand away.
- The start pose can leave the hand beside a tall jar under the lid's rim with the gripper half open: open the
  gripper first and move sideways before rising (rising first tipped a lid 23 deg).

## Knob lid on a jar (blender)
- Knob grasp: closed fingertips sit about 1.2 cm below the TCP: TCP = max(knob top - 1.3 cm, lid disc top + 1.2 cm);
  fit the knob top's circle in the wrist cloud (the lid's tab can pull a fit 2 cm off - exclude it).
- Remove: close fully 0.6 s, lift straight about 0.10 m. Put down: descend to surface + hang + 1 cm, `K.hold()`, open, lift.
- Put on: carry about 6 cm above the rim, lower over the rim centre (`K.fit_circle` on the rim's top points), open,
  move away, then `t = K.surface_tilt(P_wrist, rim_xy, r_rim + 0.01, rim_z - 0.01, rim_z + 0.08)` from about 0.2 m above.
- Jam fix A (worked 2 of 4): closed fingers from 2.5 cm inside the high edge (high side = -t["n"] xy), straight line
  3.5 cm toward the low side and 3.5 cm down.
- Jam fix B (worked 2 of 2, both where A stalled on wide low knobs): re-grasp the knob with the fingers along the
  tilt axis, lift 1-2 cm, shift 6-10 mm toward the low side, lower to a stall, release. Re-measure the tilt after each.

## Hinged lid (electric kettle)
- Find the hinge with a y-z (or x-z) slice across the lid: the standing lid is a column above the rim, its foot at rim
  height is the hinge; a plane fit gave a false slope.
- Close (two tasks): grip the free top edge and `K.rotate_about(hinge, hinge_axis, a, T)` past 85-100 deg, or push the
  outer face near its top along a keep-hand arc, then press the far half with `K.press(..., correct=1, back=0)`.
- Open: press the lid button on top of the handle (kitchen-controls); it also reopens a closed lid.

## Stand-mixer head (tilt head, hinge at the back)
- Close (one task): hinge from depth slices (foot of the head's bowl-side face); hand down with its 0.2 m-wide side
  along the hinge axis; `K.rotate_about(hinge, axis, a, T, keep_hand=True, correct=1)` to about 20 deg past closed.
  Do the wrist turn at a via pose 0.2 m in front, then a straight line in at about 0.12 m/s.
- Open (one task, 1.5-2 cm gap underneath): closed fingers pitched up 25 deg pushed into the free end's front face with
  2-4 cm preload, then rotate hand and TCP together about a hinge guessed toward the rear and low, about 110 deg (80 was
  not enough). Push hinged parts along the hand's approach, never across the fingers (that slipped).
