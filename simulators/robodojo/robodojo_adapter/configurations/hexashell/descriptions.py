"""Profile text for the workspace. Numerical limits come from the same constants as the controller."""
import math

from . import kinematics as hexa
from . import parameters as HG

NUMBERS = {
    "reach_m": f"{HG.REACH_M:g}", "reach_deg": f"{math.degrees(HG.REACH_RAD):g}", "block_mm": f"{HG.BLOCK_LAG_M * 1000:g}",
    "near_m": f"{HG.NEAR_MISS_M:g}", "near_deg": f"{math.degrees(HG.NEAR_MISS_RAD):g}", "flip": f"{HG.FLIP_PITCH:g}",
    "swing_off": f"{HG.SWING_OFF_M:g}", "swing_dip": f"{HG.SWING_DIP_M:g}", "raise_mm": f"{HG.CLEAR_RAISE_M * 1000:g}",
    "line_cm": f"{hexa.GENTLE.line_m * 100:g}", "cruise_cm": f"{hexa.FAST.cruise_m * 100:g}",
    "joint": f"{hexa.GENTLE.joint:g}", "joint_cruise": f"{hexa.FAST.joint_cruise:g}",
    "tip_mm": f"{hexa.TIP_CLEARANCE * 1000:g}", "joint_clear_cm": f"{hexa.JOINT_CLEARANCE * 100:g}",
    "tip_beyond_cm": f"{hexa.TIP_BEYOND * 100:g}", "descent_cm": f"{HG.DESCENT_M * 100:g}",
    "rest_mm": f"{HG.OPEN_RAISE_LAG_M * 1000:g}", "shift_mm": f"{HG.HELD_SHIFT_M * 1000:g}",
    "grip_steps": f"{HG.GRIP_ACTIONS}", "closed": f"{HG.CLOSED:g}", "jammed": f"{HG.JAMMED:g}",
    "open_gap": f"{HG.OPEN_GAP_M:g}", "free_gap_cm": f"{HG.FREE_GAP_M * 100:g}", "short": f"{HG.RELEASE_SHORT:g}",
    "near_arm_cm": f"{HG.NEAR_ARM_M * 100:g}",
}
HEXA_ENDS = "A newer goal of the device or its stop ends it (ended); one that is malformed ends as it starts (invalid)."
HEXA_ARM = ("ARX X5 six-joint %(side)s arm, moved by goals of %(side)s_gripper/tcp, which its own inverse kinematics "
            "turns into joint targets. Between goals it holds its last joint targets. The table top is at z 0 of "
            "%(side)s_arm/base: no joint goes within %(joint_clear_cm)s cm of it, nor the fingertips, "
            "%(tip_beyond_cm)s cm beyond the TCP, within %(tip_mm)s mm.")
HEXA_MOVE = (
    "Move %(side)s_gripper/tcp to a pose: {pose: [x, y, z, qx, qy, qz, qw] of %(side)s_gripper/tcp in "
    "%(side)s_arm/base, path, gentle, contact, symmetric, steps, together}. The pose is solved once for the arm's "
    "joints, from several starts, and the nearest solution that clears the table is taken; one within %(near_m)s m "
    "and %(near_deg)s degrees is taken when the exact pose is out of reach (near_miss), and a pose at most "
    "%(raise_mm)s mm too low for the fingertips to clear the table is raised (raised_m). path: line moves the TCP on "
    "a straight line, turning on the way; swing moves the joints straight to the solution, the TCP on a curve; auto "
    "(the default) is the line, else a swing that stays within %(swing_off)s m of it and dips at most %(swing_dip)s "
    "m below its lower end. A step moves the TCP at most %(line_cm)s cm at a motion's ends and %(cruise_cm)s cm "
    "between, and a joint %(joint)s and %(joint_cruise)s rad; gentle (false by default) keeps the ends' pace all "
    "the way, for loads that slip or swing. symmetric (false) lets an open gripper asked to point within "
    "%(flip)s degrees of straight down arrive with its fingers half a turn round, the same grasp (flipped). steps "
    "stretches the motion to that many steps; together (false) stops it when the other arm's together move stops "
    "early (partner). The goal succeeds once the TCP is within %(reach_m)s m and %(reach_deg)s degrees of the pose "
    "(reached). It aborts unreachable, moving nothing, with reason and nearby (see plan); stalled when the arm "
    "stopped against something on the way and the rest was not sent; dropped when what it held slipped out on the "
    "way, except in the last %(descent_cm)s cm of a descent; blocked when it ended more than %(block_mm)s mm behind "
    "its command; short otherwise. contact (false) is for a press, a push or an insertion meant to meet resistance: "
    "the motion is not stopped early, and blocked then succeeds. Result: {stop_reason: reached | blocked | stalled "
    "| dropped | partner | short | unreachable | ended | invalid, pose of the TCP, position_error_m, "
    "orientation_error_rad, lag_m behind its command, held: up | down | back | sideways (which way it was held), "
    "path, steps of %(period)s s, planned, sent, flipped, raised_m, near_miss, curve: {off_m, dip_m} of a swing, "
    "pushing_other_arm, fingertips_resting (an open, empty descent held up more than %(rest_mm)s mm: a close there "
    "pinches an edge), dropped, holding, shifted_m (what it holds changed width by more than %(shift_mm)s mm)}; "
    "feedback: {pose}. Once it ends the arm holds its last joint targets, or where it is when it was stopped. "
    + HEXA_ENDS)
HEXA_PLAN = (
    "What a move goal would do, without moving: the request is a move goal, and optionally other, the other arm's "
    "move goal to run in the same steps. Reply: {reachable, reason, path, steps, pose the TCP would end at, "
    "raised_m, flipped, near_miss, curve, near_other_arm (it comes within %(near_arm_cm)s cm of the other arm), "
    "nearby: reachable poses near an unreachable one, each {change: lowest_height | height | pitch | yaw | "
    "other_arm, pose} in %(side)s_arm/base (other_arm: in that arm's base), and with other also other, its plan, "
    "and clash, why the two arms would meet on the way, or empty}. Nothing checks the way for objects.")
HEXA_HOME = ("Bring the arm back to the joints it started with: {}, no fields. Below its start height it first "
             "lifts straight up, up to 6 cm, then the joints swing straight home, the TCP on a curve. Result: "
             "{stop_reason: reached | blocked | dropped | ended | invalid, pose, position_error_m, "
             "orientation_error_rad, lifted_first, dropped, holding, steps of %(period)s s}; feedback: {pose}. "
             + HEXA_ENDS)
HEXA_GRIP = ("ARX X5 %(side)s parallel two-finger gripper, commanded by goals. A closed grip squeezes past the "
             "finger stop, and keeps squeezing. The TCP is the pad centre and approaches along +x; the fingers "
             "close along its y. A goal's reading is the opening last applied, which stays within a fifth of the "
             "range of the fingers: fingers stopped on something read wider than closed.")
HEXA_RESULT = ("{stop_reason: reached | caught | ended | invalid, reading, width_m: the gap between the pads "
               "estimated from the reading, holding, fingers_blocked, opened_short, something_between, steps of "
               "%(period)s s}; feedback: {reading}")
HEXA_GRASP = ("Close the fingers and keep squeezing: {}, no fields. It ends once the reading stops changing, "
              "%(grip_steps)s steps at most. holding: the fingers stopped on something, reading more than "
              "%(closed)s; fingers_blocked: they hardly closed, reading %(jammed)s or more, pressed on the table or "
              "around something as wide as the open gripper. Result: " + HEXA_RESULT + ". " + HEXA_ENDS)
HEXA_RELEASE = ("Set the fingers to an opening: {opening}, 0 (closed) to 1 (%(open_gap)s m between the pads), 1 by "
                "default. opened_short: the reading stopped more than 0.05 under the opening, the fingers blocked; "
                "caught, which aborts: they also stopped more than %(short)s short and less than %(free_gap_cm)s cm "
                "wider than what they held, so they may still be on it. something_between: a partial opening "
                "stopped more than 0.05 over it. Result: " + HEXA_RESULT + ". " + HEXA_ENDS)
HEXA_GRASPED = ("Whether the gripper holds what a close caught (data): true from a grasp that stopped on something "
                "until it opens or the reading shows it closed fully.")
