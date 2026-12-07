"""Measure the RoboCasa PandaOmron rig from MuJoCo and write catalog/robots/robocasa/robocasa-panda-omron: its
standard devices, a joint-target arm, a grip-target gripper and RGB-D cameras, which the basic configuration names
and v10 shares, the goals configuration's arm and gripper commanded by goals, and the hexashell configuration's
actuators, which take HexaShell's goals.

Run in the RoboCasa environment after `kinex-sim prepare robocasa`:
    pixi run --frozen -e robocasa python tools/robots/build_robocasa.py
"""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "simulators/robocasa"), str(Path(__file__).parent)]

import math  # noqa: E402

import rigs  # noqa: E402
from kinex_sim.core import goals  # noqa: E402
from kinex_sim.core.commands import VELOCITY_TIMEOUT_S  # noqa: E402
from kinex_sim_robocasa import goals as G  # noqa: E402
from kinex_sim_robocasa.backend import JSON, MOVE_STEPS, OPTICAL, RoboCasaSim  # noqa: E402


def deg(angle):
    return f"{math.degrees(angle):g}"


# What the hexashell configuration's goals do (kinex_sim_robocasa.goals), each a Json action's objects: the texts
# take their numbers from the goals' constants by name.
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

# What the devices' goals do (kinex_sim.core.goals, run by the backend), each a Json action's objects. A gear is
# named with its step in cm and its tolerances in m and rad.
GEARS = ", ".join(f"{name} {100 * step:g} cm within {reach:g} m and {turn:g} rad"
                  for name, (step, reach, turn) in goals.PROFILES.items())
(POSITION, ORIENTATION), ENDS = goals.LIMITS.values(), "A newer goal or a stop ends it."
MOVE = ("Move gripper/tcp in a straight line to a pose: {{pose: [x, y, z, qx, qy, qz, qw] of gripper/tcp in arm/base, "
        "profile, position_tolerance_m, orientation_tolerance_rad, max_steps}}. Each {period:g} s step commands a "
        "waypoint, a flange pose, which its operational-space controller tracks ({osc}); it covers about a "
        "third of the waypoint in the step. profile is the gear, the most a waypoint lies from the TCP and how "
        f"near the pose the TCP has reached it: {GEARS}; standard by default. A turn about the TCP takes part of the "
        "step: it sweeps the flange, {radius:.3f} m away, at most half the step. position_tolerance_m "
        f"({POSITION[0]:g} to {POSITION[1]:g}) and orientation_tolerance_rad ({ORIENTATION[0]:g} to "
        f"{ORIENTATION[1]:g}) replace the gear's tolerances. max_steps (1 to {MOVE_STEPS}, {MOVE_STEPS} by default) "
        "bounds the goal's steps. The goal succeeds once the TCP is within the tolerance of the pose (reached) or has "
        "taken max_steps steps (max_steps, the result's errors saying how far it is from the pose), and aborts when "
        "the TCP stalls, as against an obstacle or short of a pose the arm cannot reach, or moves away from the pose "
        "on two steps running (diverging). Result: {{stop_reason: reached | stalled | diverging | max_steps | ended, "
        "pose of the TCP, position_error_m, orientation_error_rad, steps}}; feedback: the errors and steps. Once it "
        f"ends the arm holds its last waypoint if it succeeded, else the measured flange pose. {ENDS}")
OPENING = "the fingers' measured opening, 0 touching to 1 at their stops, which the grip joint does not state"
GRASP = (f"Close the fingers and keep squeezing: {{}}, no fields. The goal succeeds once the fingers have closed "
         f"(reached: nothing is between them) or have stopped short (stalled, as on an object), and aborts if they "
         f"are still moving after {goals.GRIP_STEPS} steps (late). Result: {{stop_reason: reached | stalled | late | "
         f"ended, opening, steps}}, opening {OPENING}; feedback: opening and steps. {ENDS}")
RELEASE = (f"Open the fingers: {{opening}}, a measured opening from 0 (closed) to 1 (open), fully open by default; "
           f"it commands the grip joint to 1 - 2 x opening. The goal succeeds once the opening is reached and aborts "
           f"when the fingers stall or are still moving after {goals.GRIP_STEPS} steps (late). Result and feedback: "
           f"as grasp's. {ENDS}")


def gripper_urdf(model, controller, fingers):
    """The integrated native command drives each finger's position actuator over its range."""
    joints = [{"name": "gripper", "type": "revolute", "parent": "base_link", "child": "drive",
               "axis": (0, 0, 1), "limits": (-1, 1)}]
    # The native command moves finger 1 by -v and finger 2 by +v within [-1, 1].
    for finger, sign, low, high in zip(fingers, (-1, 1), controller.actuator_min,
                                       controller.actuator_max):
        body = model.body(finger).id
        jid = rigs.body_joint(model, body)
        joints.append({"name": model.joint(jid).name, "type": "prismatic", "parent": "base_link",
                       "child": finger.rsplit("_", 1)[1], "origin": rigs.body_local(model, body),
                       "axis": model.jnt_axis[jid], "limits": model.jnt_range[jid],
                       "mimic": ("gripper", sign * (high - low) / 2, (high + low) / 2)})
    return rigs.urdf(
        "panda_hand",
        "RoboCasa Panda hand (robosuite panda_gripper.xml). gripper is a geometry-less virtual "
        "drive joint carrying robosuite's integrated gripper command (-1 open, +1 closed); each "
        "finger joint mimics the position its actuator is commanded to, not a measurement.",
        ["base_link", "drive", "leftfinger", "rightfinger"], joints)


def main():
    sim = RoboCasaSim(configuration="goals")  # upstream's own controllers, whose OSC clip the goals' texts state
    sim.reset(sim.default_task, 0)
    model, data, robot = sim.model, sim.data, sim.robot
    near, far = (model.vis.map.znear * model.stat.extent, model.vis.map.zfar * model.stat.extent)
    body = {name: model.body(name).id for name in (
        "mobilebase0_support", "robot0_link0", "robot0_right_hand", "gripper0_right_right_gripper",
        "gripper0_right_eef")}
    pose = {name: rigs.body_world(data, bid) for name, bid in body.items()}
    top, flange, hand = pose["mobilebase0_support"], pose["robot0_right_hand"], pose["gripper0_right_right_gripper"]

    def optical(camera):
        cid = model.camera(camera).id
        return rigs.transform(data.cam_xpos[cid], data.cam_xmat[cid].reshape(3, 3) @ OPTICAL)

    low, high = robot.part_controllers["base"].control_limits
    # Upstream's OSC_POSE clips each step's change of its goal to these per axis.
    clip = robot.part_controllers["right"].output_max
    osc = f"by at most {clip[:3].max() * 100:g} cm and {clip[3:].max():g} rad per axis every {sim.period:g} s"

    def arm(description, **options):
        return rigs.joint("arm", description, list(robot.robot_joints), robot.init_qpos,
                          rigs.pose_frame("torso:top", rigs.relative(top, pose["robot0_link0"])), **options)

    def gripper(description, goals=True):
        profile = rigs.gripper(
            "gripper",
            description + " Fingers close along the base x axis. The grip joint is the applied command, not a "
            "measured opening, so fingers stalled on an object do not show in it.",
            "gripper",
            rigs.pose_frame("arm:flange", rigs.relative(flange, hand)),
            rigs.pose_frame("gripper:base", rigs.relative(hand, pose["gripper0_right_eef"])),
            quantity="a normalized command", note="The applied command moves 0.2 toward it every 0.05 s.",
            state="The applied grip command, not a measured opening, stamped at acquisition.",
            opened=-1.0, closed=1.0, targets=not goals)
        for name, text in (("grasp", GRASP), ("release", RELEASE)) if goals else ():
            rigs.action(profile, name, JSON, text)
        return profile

    # The arm's goals, whose waypoints upstream's OSC tracks: it takes no targets on a topic, and its stop holds the
    # measured flange pose, as the world holds a pose group.
    radius = float(np.linalg.norm(rigs.relative(flange, pose["gripper0_right_eef"])[:3, 3]))
    goal_arm = rigs.action(arm("Franka Panda seven-joint arm, moved by goals of gripper/tcp, whose waypoints "
                               "its operational-space controller tracks.", tip_pose=True, targets=False),
                           "move", JSON, MOVE.format(period=sim.period, osc=osc, radius=radius))
    goal_arm["operations"]["stop"]["description"] = "Stop motion and hold the measured flange pose."
    devices = {
        "world": rigs.world("World time and waits of a household kitchen."),
        "base": rigs.locomotion(
            "base",
            "Omron holonomic mobile base. Full-scale velocity is 1 m/s and 1.5 rad/s. Its base frame is the "
            "chassis origin, 21 cm ahead of the yaw axis.",
            dict(zip(("vx", "vy", "wz"), zip(low, high))),
            {"parent": None, "translation_m": None, "rotation_xyzw": None},
            timeout_s=VELOCITY_TIMEOUT_S),
        "torso": rigs.joint(
            "torso",
            "Prismatic lift of the Omron base.",
            ["mobilebase0_joint_torso_height"], robot.init_torso_qpos,
            rigs.frame("base:base", (0, 0, 0), (0, 0, 0, 1)), tip="top", model="torso.urdf"),
        # The standard devices, basic's: joint targets for the arm and grip targets for the gripper, on topics.
        "arm": arm("Franka Panda seven-joint arm."),
        "gripper": gripper("Panda parallel two-finger gripper.", False),
    }
    # The goals configuration: the arm's move and the gripper's grasp and release, in place of targets.
    by_goals = {"arm": goal_arm,
                "gripper": gripper("Panda parallel two-finger gripper, commanded by its grasp and release goals.")}
    hexashell = goal_devices(sim, {**devices, **by_goals}, arm, low, high)
    for name, camera, parent, frame in (
            ("camera_left", "robot0_agentview_left", "torso:top", top),
            ("camera_right", "robot0_agentview_right", "torso:top", top),
            ("camera_wrist", "robot0_eye_in_hand", "arm:flange", flange)):
        side = name.split("_")[1]
        view = (f"camera on the torso lift, behind and above the robot's {side} side, looking forward and down "
                "past the arm." if side != "wrist" else "camera on the hand, looking along the fingers.")
        mount = rigs.pose_frame(parent, rigs.relative(frame, optical(camera)))
        devices[name] = rigs.camera(name, f"RGB-D {view}", sim.intrinsics(camera), mount, (near, far))
    files = {
        "devices/torso/torso.urdf": rigs.mujoco_chain(
            model, ["mobilebase0_fixed_support", "mobilebase0_support"], "omron_torso",
            "Omron base lift measured from MuJoCo mobilebase0_base..mobilebase0_support; top is "
            "the support body frame, where the arm is mounted.", tip="top"),
        "devices/arm/arm.urdf": rigs.mujoco_chain(
            model, [*(f"robot0_link{i}" for i in range(1, 8)), "robot0_right_hand"], "panda_arm",
            "RoboCasa Panda arm measured from MuJoCo robot0_link0..robot0_right_hand; flange is "
            "the hand body frame."),
        "devices/gripper/gripper.urdf": gripper_urdf(
            model, robot.part_controllers["right_gripper"],
            ("gripper0_right_leftfinger", "gripper0_right_rightfinger")),
    }
    order = ["world", "base", "torso", "arm", "gripper", "camera_left", "camera_right",
             "camera_wrist"]
    rigs.write_rig(ROOT / "catalog/robots/robocasa/robocasa-panda-omron",
                   rigs.workspace("robocasa-panda-omron", "RoboCasa Panda Omron", "mobile",
                                  "Franka Panda on an Omron mobile base"),
                   {name: devices[name] for name in order}, files,
                   # basic names the standard devices, and v10 is basic with a library in the workspace.
                   {"basic": {}, "goals": by_goals, "hexashell": hexashell, "v10": {}})
    sim.close()


def goal_devices(sim, devices, arm, low, high):
    """The hexashell configuration's actuators: each takes its goals, and no targets on a topic."""
    import copy
    limits = ", ".join(f"{limit:g}" for limit in G.Arm(sim).torque_max)
    goal_arm = arm(
        "Franka Panda seven-joint arm, moved by goals of gripper/tcp, which its operational-space controller tracks. "
        "Between goals it holds the pose it last reached in arm/base. " + HEXA_GAVE_WAY % HEXA_NUMBERS,
        tip_pose=True, targets=False,
        effort=f"Effort is each joint's motor torque in N m, at most {limits}.")
    rigs.action(goal_arm, "move", JSON, HEXA_MOVE % HEXA_NUMBERS)
    rigs.action(goal_arm, "push", JSON, HEXA_PUSH % HEXA_NUMBERS)
    goal_arm["operations"]["stop"]["description"] = "End the goal and hold the measured gripper/tcp pose."
    gripper = copy.deepcopy(devices["gripper"])
    for name in ("grasp", "release"):  # HexaShell's take the place of the goals configuration's, after grasped and stop
        del gripper["operations"][name]
    stop = gripper["operations"].pop("stop")
    gripper["operations"]["grasped"] = rigs.operation(
        HEXA_GRASPED, "topic", "output", "/gripper/grasped", "std_msgs/msg/Bool", rigs.qos(durability="transient_local"))
    gripper["operations"]["stop"] = stop
    rigs.action(gripper, "grasp", JSON, HEXA_GRASP % HEXA_NUMBERS)
    rigs.action(gripper, "release", JSON, HEXA_RELEASE % HEXA_NUMBERS)
    base = rigs.locomotion(
        "base", devices["base"]["description"], dict(zip(("vx", "vy", "wz"), zip(low, high))),
        devices["base"]["frames"]["base"], timeout_s=VELOCITY_TIMEOUT_S, goals=("drive",))
    rigs.action(base, "drive", JSON, HEXA_DRIVE % HEXA_NUMBERS)
    base["operations"]["stop"]["description"] = "End the goal and command zero velocity."
    torso = copy.deepcopy(devices["torso"])
    del torso["operations"]["joint_target"]
    rigs.action(torso, "move", JSON, HEXA_LIFT % HEXA_NUMBERS)
    torso["operations"]["stop"]["description"] = "End the goal and hold the measured height."
    return {"arm": goal_arm, "gripper": gripper, "base": base, "torso": torso}


if __name__ == "__main__":
    main()
