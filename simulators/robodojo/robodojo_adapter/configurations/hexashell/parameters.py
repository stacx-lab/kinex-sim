"""Control thresholds and motion limits in SI units unless marked otherwise.

Adapted from HexaShell (Apache 2.0), hexashell/motion/driver.py.
"""
import math

# After the last waypoint: at most this many steps until every joint is within SETTLE_TOL (rad); settling ends
# once no joint moved more than SETTLE_STILL over 2 steps: the arm stands against something.
SETTLE_ACTIONS, SETTLE_TOL, SETTLE_STILL = 8, .01, .001
# A move has reached its pose within these.
REACH_M, REACH_RAD = .01, math.radians(5.)
# The grasp point lagging its command by more than this after settling: something blocks it.
BLOCK_LAG_M = .005
# A pose the solver gets this close to is accepted when the exact one is out of reach.
NEAR_MISS_M, NEAR_MISS_RAD = .02, math.radians(8.)
# The other arm counts as pushed when one of its links is this far off its own command with the arms' centre lines
# closer than PUSH_GAP_M, and as right next to an arm when they come within NEAR_ARM_M.
OTHER_PUSH_M, NEAR_ARM_M, PUSH_GAP_M = .005, .08, .20
# An open, empty gripper may arrive with its fingers half a turn round only when asked to point about straight down.
FLIP_PITCH = 85.
# When the straight line fails, an auto path swings the joints only if the grasp point then stays within
# SWING_OFF_M of the line and dips at most SWING_DIP_M below its lower end.
SWING_OFF_M, SWING_DIP_M = .03, .01
# A target at most this much too low for the fingertips to clear the table is raised to the lowest height that
# clears it.
CLEAR_RAISE_M = .005
# A move stops sending the rest of its plan when the arm has stalled: its excess lag (how far the grasp point is
# behind the command, less the command's own last step) is over STOP_LAG_M and has grown for 2 steps, and over
# those 2 steps the grasp point moved less than STOP_MOVED of the command's travel and less than STOP_MOVED_M.
STOP_LAG_M, STOP_MOVED, STOP_MOVED_M = .015, .5, .006
# While a move carries what the arm holds, a reading at or below DROP_READING means it slipped out, and the rest
# is not sent, except in the last DESCENT_M of going down, where touching down can look like a slip.
DROP_READING, DESCENT_M = .005, .02
# Which way a blocked arm was held: the part of the move it did not make pointing up or down by at least HELD_SHARE
# of its length is held down or held up; along the move by at least ALONG_SHARE, held back; else pushed sideways.
HELD_SHARE, ALONG_SHARE = .5, .7
# A descent with the gripper open and empty that ends held up by more than this has its fingertips resting on
# something: a close there pinches an edge.
OPEN_RAISE_LAG_M = .010
# What an arm holds has shifted in the fingers when the width it holds is more than this off that at the close.
HELD_SHIFT_M = .003
# Pointing at least this steeply down, nearby poses also try heights down to REACH_LOWER_M below the asked one.
REACH_LOWER_PITCH, REACH_LOWER_M = 80., .25
# A gripper: at most this many steps for one opening change. A squeezing gripper reading at most CLOSED has closed
# fully, nothing between the pads; one reading at least JAMMED has hardly closed, the fingers blocked.
GRIP_ACTIONS, CLOSED, JAMMED = 12, .01, .78
# The gap between the pads (m) for a reading: while squeezing GAP0 + GAP_PER_UNIT * reading, else
# FREE_GAP_AT_ZERO + FREE_GAP_PER_UNIT * reading; fully open, OPEN_GAP_M.
GAP0, GAP_PER_UNIT, FREE_GAP_AT_ZERO, FREE_GAP_PER_UNIT, OPEN_GAP_M = .0023, .1091, -.0193, .108, .089
# An open while the arm holds something that stops more than RELEASE_SHORT short of its opening, with the fingers
# less than FREE_GAP_M wider than the width held, may still be on what it held.
FREE_GAP_M, RELEASE_SHORT = .02, .15
MOVE_FIELDS = ("pose", "path", "gentle", "contact", "symmetric", "steps", "together", "other")
