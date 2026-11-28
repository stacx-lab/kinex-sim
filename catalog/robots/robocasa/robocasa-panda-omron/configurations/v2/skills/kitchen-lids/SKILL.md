---
name: kitchen-lids
description: Remove, put on and close lids with the PandaOmron - knob lids on jars (blender), seating checks with K.surface_tilt and the jam fix, hinged lids (electric kettle) closed by rotating about the hinge, and depth checks that a lid is really shut.
---
# Lids

## Facts (verified over several tasks)
- A lid that looks shut in the image can be 10-14 deg open: judge it with depth (`K.surface_tilt` on the lid top, or a
  vertical slice of the cloud through the hinge), never with the picture (two tasks).
- A tilted lid does not count as on: a lid released over a jar landed tilted 9-12 deg with its plug jammed on the rim
  (both releases in one task) and success came only once it was seated (< 1 deg).
- Lifting a lid off and setting it down succeeded during the lift after opening the gripper, not during the open
  wait: move the hand away after every release.
- The start pose can hide a tall jar: move the hand up first (a straight line to a hand-down view 0.13 m above the
  lid took about 1 s). At torso 0 a hand-down TCP reaches only about 1.47-1.52 m; raise the torso for higher views.

## Knob lid on a jar (blender)
- Knob grasp (two tasks): the closed fingertips sit about 1.2 cm below the TCP, so command TCP = max(knob top - 1.3 cm,
  lid disc top + 1.2 cm) - full pad depth on a tall knob, just above the disc on a short one.
- Remove (one task): fit a circle to the knob top in the wrist cloud, TCP 1.3 cm below the knob top, close fully
  0.6 s, lift straight about 0.10 m - the plug came out first try. Put it down: measure how far it hangs below the
  TCP (its lowest points in the cloud), descend to surface + hang + 1 cm, accept the stall, `K.hold()`, open, lift.
- Put on (one task): grasp the knob top-down, carry about 6 cm above the rim, lower over the rim centre
  (`K.fit_circle` on the rim's top points -> rim_xy, r_rim), open and move away; then `t = K.surface_tilt(P_wrist,
  rim_xy, r_rim + 0.01, rim_z - 0.01, rim_z + 0.08)` viewed from about 0.2 m above. Seated < 1 deg (and about 1.5 cm
  lower than jammed).
- Jam fix (worked in 3 s): closed fingers, start 2.5 cm inside the high edge (high side = -t["n"] xy), straight line
  3.5 cm toward the low side and 3.5 cm down. Straight-down presses stalled; re-grasps only moved the tilt.

## Hinged lid (electric kettle; other hinged covers and heads are untested - start from the same measurements)
- Find the hinge with a y-z (or x-z) slice of the merged clouds across the lid: the standing lid is a dark column
  above the rim and its foot at rim height is the hinge; a plane fit gave a false slope.
- Close by rotating about the hinge (two tasks): grip the lid's free top edge and `K.rotate_about(hinge,
  hinge_axis, a, T)` past 85-100 deg; or push the outer face near its top along a fixed-orientation arc about the
  hinge, then press the far half down with `K.press(..., correct=1)` (with correct=0 the press stopped 2.8 cm short
  and left it 10-14 deg open). Fingertip pushes alone slipped off.
- Open: press the lid button on top of the handle (kitchen-controls). Pressing it reopens a closed lid, so do not
  press it when the lid must stay shut.
- Before switching the kettle on, check the lid lies flat (depth level across the opening).
