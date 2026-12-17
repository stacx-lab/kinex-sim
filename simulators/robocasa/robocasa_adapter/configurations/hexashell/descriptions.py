"""Action descriptions and thresholds for the exported device profiles."""
import math

from . import parameters as G


def deg(angle):
    return f"{math.degrees(angle):g}"


HEXA_NUMBERS = {
    "period": f"{G.DT:g}", "strain_bend": deg(G.STRAIN_BEND), "give_way_cm": f"{G.GIVE_WAY_M * 100:g}",
    "stretch": deg(G.STRETCH_STOP), "give_way_bend": deg(G.GIVE_WAY_BEND), "min_speed": f"{G.MIN_SPEED:g}",
    "speed": f"{G.ARM_SPEED:g}", "turn": deg(G.ARM_TURN), "slow_room": deg(G.SLOW_ROOM),
    "arrived_m": f"{G.ARRIVED[0]:g}", "arrived_deg": deg(G.ARRIVED[1]), "press_low": f"{G.PRESS_RANGE[0]:g}",
    "press_high": f"{G.PRESS_RANGE[1]:g}", "tilt_max": f"{G.TILT_MAX:.3g}", "touch_max": f"{G.TOUCH_MAX:g}",
    "slid": f"{G.SLID_M:g}", "grip_steps": f"{G.GRIP_STEPS_MAX}", "hold_min": f"{G.HOLD_MIN_M:g}",
    "stroke": f"{G.FINGER_STROKE_M:g}", "grip_step": f"{G.GRIP_STEP / 2:g}", "eased": f"{G.EASED_EMPTY_M:g}",
    "drive_max": f"{G.DRIVE_MAX_M:g}", "base_speed": f"{G.BASE_SPEED:g}", "base_turn": f"{G.BASE_TURN:g}",
    "base_tol_m": f"{G.BASE_TOL[0]:g}", "base_tol_deg": deg(G.BASE_TOL[1]), "off_m": f"{G.BASE_OFF[0]:g}",
    "off_deg": deg(G.BASE_OFF[1]), "off_steps": f"{G.BASE_OFF[2]}", "torso_min": f"{G.TORSO_MIN_SPEED:g}",
    "torso_speed": f"{G.TORSO_SPEED:g}", "torso_tol": f"{G.TORSO_TOL:g}",
}
HEXA_ENDS = "A newer goal of the device or its stop ends it (ended); one that is malformed ends as it starts (invalid)."
HEXA_GAVE_WAY = ("A goal or a hold gives way: when a motor reaches its torque limit with the elbow less than "
            "%(strain_bend)s degrees short of straight, the hand goes %(give_way_cm)s cm toward the shoulder "
            "(strained); when the elbow comes within %(stretch)s degrees of straight, the arm goes back along its "
            "joints until the elbow is %(give_way_bend)s degrees more bent (stretched). It then holds where that "
            "leaves it.")
HEXA_MOVE = ("Move gripper/tcp through poses on straight lines: {pose: [x, y, z, qx, qy, qz, qw] of gripper/tcp in "
        "arm/base, or poses: a list of 1 to 512 of them, speed_m_s}. The TCP goes rest to rest through them, turning "
        "on the way, at most speed_m_s (%(min_speed)s to %(speed)s, the default) and %(turn)s degrees per second, "
        "and slower where its way leaves the elbow less than %(slow_room)s degrees short of straight. Nothing checks "
        "the way for reach or for obstacles. The goal succeeds once the TCP is within %(arrived_m)s m and "
        "%(arrived_deg)s degrees of the last pose (reached). It aborts when the TCP stays behind its way without "
        "keeping up, or far from the pose without closing in, as against an obstacle (blocked); when it comes to "
        "rest farther from the pose than that (short); or when the arm gives way (strained, stretched). Result: "
        "{stop_reason: reached | blocked | short | strained | stretched | ended | invalid, pose of the TCP, "
        "position_error_m, orientation_error_rad, steps of %(period)s s, elbow_bend_rad short of straight, "
        "gave_way_m}; feedback: {pose, elbow_bend_rad}. Once it ends the arm holds the pose if it reached it, else "
        "where it is. " + HEXA_ENDS)
HEXA_PUSH = ("Push a hinged part the hand touches around its hinge, without holding it: {center: a point of the hinge "
        "line in arm/base, axis: its direction ([0, 0, 1] by default), angle_rad: how far, + counter-clockwise seen "
        "from the axis's tip (-pi to pi, not 0), direction: the way to push in arm/base (by default along the TCP's "
        "circle about the hinge), press_m (%(press_low)s to %(press_high)s, 0.03 by default), tilt_rad (0 to "
        "%(tilt_max)s, 0.436 by default)}. The TCP goes along direction until it meets the part (%(touch_max)s m at "
        "most), then keeps aiming press_m past itself, leaned tilt_rad from direction toward the way the part turns, "
        "turning with the part and pressing deeper while it turns slowly. The goal succeeds once the TCP has gone "
        "angle_rad around the hinge (angle). It aborts when the TCP met nothing (no_touch), came %(slid)s m nearer "
        "to or farther from the hinge, as a hand that slid off (slid), turned the part no further at the deepest "
        "press (stalled), ran out of pushes (cycles), or when the arm gives way (strained, stretched). Result: "
        "{stop_reason: angle | no_touch | slid | stalled | cycles | strained | stretched | ended | invalid, angle_rad "
        "the TCP went around the hinge, touched, touch_m, press_m, drift_m, hinge_shift_m, hand_angle_rad, pose of "
        "the TCP, steps of %(period)s s, elbow_bend_rad, gave_way_m}; feedback: {pose, elbow_bend_rad}. Once it ends "
        "the arm holds where it is. " + HEXA_ENDS)
HEXA_GRIP_RESULT = ("{stop_reason: reached | late | ended | invalid, width_m: the gap between the fingers, opening: the "
               "one set, holding, held_back, steps of %(period)s s}; feedback: {width_m}")
HEXA_GRASP = ("Close the fingers and keep squeezing: {}, no fields. The goal succeeds once the fingers have stopped "
         "(reached), and aborts if they still move after %(grip_steps)s steps (late). holding says whether they "
         "stopped on something, more than %(hold_min)s m apart. Result: " + HEXA_GRIP_RESULT + ". The gripper keeps "
         "squeezing once it ends. " + HEXA_ENDS)
HEXA_RELEASE = ("Set the fingers to an opening: {opening}, 0 (closed) to 1 (%(stroke)s m between the pads) in steps of "
           "%(grip_step)s, 1 by default. It succeeds and aborts as grasp does. holding: fingers that close and stop "
           "at least 0.005 m wider than the opening hold what is between them; after a grasp that holds, an opening "
           "under the held width is a light hold, which holds while the gap stays %(eased)s m wider than the "
           "opening. held_back: fingers that open and stop at least 0.005 m narrower than the opening are stopped "
           "from outside. Result: " + HEXA_GRIP_RESULT + ". The gripper keeps the opening once it ends. " + HEXA_ENDS)
HEXA_GRASPED = ("Whether the fingers hold something (data): as the last grasp or release found, and false once the gap "
           "has closed on nothing since.")
HEXA_DRIVE = ("Drive to a pose, or turn about a floor point: {pose: [x, y, yaw] in base/odom} drives straight there, "
         "turning the shorter way round on the way (%(drive_max)s m at most); {about: [x, y] in base/odom, turn_rad} "
         "turns the base rigidly by turn_rad (+ to the left, -pi to pi, not 0) about that point, so the base and a "
         "hand the arm holds still go round it on circles, as with the hand on a door's handle and the point at its "
         "hinge. Rest to rest at most %(base_speed)s m/s and %(base_turn)s rad/s. The goal succeeds once the base is "
         "within %(base_tol_m)s m and %(base_tol_deg)s degree of the pose (reached). It aborts when the base stops "
         "moving short of the pose (blocked), is held %(off_m)s m or %(off_deg)s degrees off its way for "
         "%(off_steps)s steps (pushed, with off_path: metres ahead and to the left of where it should be, and "
         "radians turned), or when the arm it carries gives way (arm_strained, arm_stretched; see arm). Result: "
         "{stop_reason: reached | blocked | pushed | arm_strained | arm_stretched | ended | invalid, pose, "
         "position_error_m, heading_error_rad, steps of %(period)s s}; feedback: {pose}. The base rests once it "
         "ends. " + HEXA_ENDS)
HEXA_LIFT = ("Move the lift to a height: {height_m, speed_m_s}. The height moves rest to rest at most speed_m_s "
        "(%(torso_min)s to %(torso_speed)s, the default). The goal succeeds once the lift rests within "
        "%(torso_tol)s m of it (reached). It aborts when the lift stops short of it (stalled), or when the arm it "
        "carries gives way (arm_strained, arm_stretched; see arm). Result: {stop_reason: reached | stalled | "
        "arm_strained | arm_stretched | ended | invalid, height_m, position_error_m, steps of %(period)s s}; "
        "feedback: {height_m}. The lift holds its height once it ends. " + HEXA_ENDS)
