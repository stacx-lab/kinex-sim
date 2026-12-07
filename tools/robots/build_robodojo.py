"""Measure the RoboDojo dual ARX X5 rig and write catalog/robots/robodojo/robodojo-arx-x5.

Chains come from the X5 URDF; mounts and cameras are measured in the live Isaac
scene. Runs in the native environment after `kinex-sim prepare robodojo`:
    pixi run --frozen -e robodojo-native env PYTHONPATH=src:simulators/robodojo:.runtime/robodojo \
        python tools/robots/build_robodojo.py
"""
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "simulators/robodojo"), str(Path(__file__).parent)]

import rigs  # noqa: E402
from kinex_sim_robodojo import grip, hexa, hexa_goals, move  # noqa: E402
from kinex_sim_robodojo.backend import JSON, RoboDojoSim, runtime  # noqa: E402

ARM = "ARX X5 six-joint {side} arm"
# What the goals configuration's goals do (kinex_sim_robodojo.move and grip), each a Json action's objects. A gear
# is named with its step in cm and its tolerances in m and rad.
GOALS = ", moved by goals of {side}_gripper/tcp through its own IK"
GEARS = ", ".join(f"{name} {100 * step:g} cm within {reach:g} m and {turn:g} rad"
                  for name, (step, reach, turn) in move.PROFILES.items())
(POSITION, ORIENTATION), ENDS = move.LIMITS.values(), "A newer goal or a stop ends it."
# A step that moves an arm too far ends the goals it concerns (move.unsafe).
UNSAFE = (f"a step moves a TCP more than {move.MOVED[0]:g} m or {move.MOVED[1]:g} rad, or that of an arm holding "
          f"still more than {move.HELD[0]:g} m or {move.HELD[1]:g} rad (unsafe_motion)")
MOVE = ("Move {side}_gripper/tcp in a straight line to a pose: {{pose: [x, y, z, qx, qy, qz, qw] of {side}_gripper/tcp "
        "in {side}_arm/base, profile, position_tolerance_m, orientation_tolerance_rad, max_steps}}. profile is the "
        "gear, the most a {period:g} s step moves the TCP and how near the pose it has reached it: "
        f"{GEARS}; standard by default. A turn about the TCP takes part of the step: it sweeps the flange, "
        f"{move.RADIUS:.3f} m away, at most half the step. position_tolerance_m ({POSITION[0]:g} to {POSITION[1]:g}) "
        f"and orientation_tolerance_rad ({ORIENTATION[0]:g} to {ORIENTATION[1]:g}) replace the gear's tolerances. "
        f"max_steps (1 to {move.MAX_STEPS}, {move.MAX_STEPS} by default) bounds the goal's steps. The goal succeeds "
        "once the TCP is within the tolerance of the pose (reached) or has taken max_steps steps (max_steps, the "
        "result's errors saying how far it is from the pose), and aborts when the TCP stalls, moves away from the "
        f"pose on two steps running (diverging), when {UNSAFE} or when a step has no IK solution (unreachable). "
        "Before it is unreachable the TCP "
        "goes, once, for a pose the arm can reach within the tolerance of the goal's, if there is one. Result: "
        "{{stop_reason: reached | stalled | diverging | unsafe_motion | unreachable | max_steps | ended, pose of the "
        "TCP, position_error_m, orientation_error_rad, steps, recovered: whether it went for such a pose}}; "
        f"feedback: the errors and steps. {ENDS}")
GRASP = (f"Close the fingers and keep squeezing: {{}}, no fields. The goal succeeds once the fingers have closed "
         f"(reached: nothing is between them) or have stopped short (stalled, as on an object), and aborts if they "
         f"are still moving after {grip.MAX_STEPS} steps (late) or {UNSAFE}. Result: {{stop_reason: reached | "
         f"stalled | late | unsafe_motion | ended, opening, steps}}, opening as joint_state gives it; feedback: "
         f"opening and steps. {ENDS}")
RELEASE = (f"Open the fingers: {{opening}}, a grip joint position, fully open by default. The goal succeeds once "
           f"the opening is reached and aborts when the fingers stall, are still moving after {grip.MAX_STEPS} "
           f"steps (late) or a step is unsafe as for grasp. Result and feedback: as grasp's. {ENDS}")


# What the hexashell configuration's goals do (kinex_sim_robodojo.hexa_goals), each a Json action's or service's
# objects: the texts take their numbers from its constants by name.
HG = hexa_goals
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


def hexa_devices(side, base, period):
    """The hexashell configuration's arm and gripper of one side: goals, the arm's plan and the gripper's grasped."""
    numbers = {**NUMBERS, "side": side, "period": f"{period:g}"}
    profile = rigs.joint(f"{side}_arm", HEXA_ARM % numbers, [f"joint{i}" for i in range(1, 7)], [0.0] * 6, base,
                         tip_pose=True, targets=False)
    stop = profile["operations"].pop("stop")
    profile["operations"]["plan"] = rigs.operation(HEXA_PLAN % numbers, "service", "input", f"/{side}_arm/plan",
                                                   "custom_interfaces/srv/Json")
    profile["operations"]["stop"] = {**stop, "description": "End the goal and hold the measured posture."}
    rigs.action(profile, "move", JSON, HEXA_MOVE % numbers)
    rigs.action(profile, "home", JSON, HEXA_HOME % numbers)
    grip_profile = rigs.gripper(
        f"{side}_gripper", HEXA_GRIP % numbers, f"{side}_gripper",
        rigs.frame(f"{side}_arm:flange", (0, 0, 0), (0, 0, 0, 1)),
        rigs.frame(f"{side}_gripper:base", move.TCP, (0, 0, 0, 1)), targets=False)
    stop = grip_profile["operations"].pop("stop")
    grip_profile["operations"]["grasped"] = rigs.operation(
        HEXA_GRASPED, "topic", "output", f"/{side}_gripper/grasped", "std_msgs/msg/Bool",
        rigs.qos(durability="transient_local"))
    grip_profile["operations"]["stop"] = stop
    rigs.action(grip_profile, "grasp", JSON, HEXA_GRASP % numbers)
    rigs.action(grip_profile, "release", JSON, HEXA_RELEASE % numbers)
    return profile, grip_profile


def arm(side, base, period, goals=False):
    """An arm, moved by joint targets, or in the goals configuration by goals."""
    profile = rigs.joint(f"{side}_arm", ARM.format(side=side) + (GOALS.format(side=side) if goals else "") + ".",
                         [f"joint{i}" for i in range(1, 7)], [0.0] * 6, base, tip_pose=True, targets=not goals)
    return rigs.action(profile, "move", JSON, MOVE.format(side=side, period=period)) if goals else profile


def gripper(side, goals=False):
    """A gripper, commanded by grip targets, or in the goals configuration by its grasp and release goals."""
    profile = rigs.gripper(
        f"{side}_gripper",
        f"ARX X5 {side} parallel two-finger gripper. A closed grip squeezes past the finger stop. The TCP is the "
        "pad centre and approaches along +x.",
        f"{side}_gripper",
        rigs.frame(f"{side}_arm:flange", (0, 0, 0), (0, 0, 0, 1)),
        rigs.frame(f"{side}_gripper:base", move.TCP, (0, 0, 0, 1)), targets=not goals)
    for name, text in (("grasp", GRASP), ("release", RELEASE)) if goals else ():
        rigs.action(profile, name, JSON, text)
    return profile


def link(sim, side, name):
    robot = sim._actuators[side][0]
    pose = sim.env.robot_manager.get_link_pose(robot, name, [0])[0]  # x, y, z, qw, qx, qy, qz
    return rigs.transform(pose[:3], rigs.quat_matrix(pose[3:7]))


def camera(sim, name, view, parent, mount):
    """A camera's RGB profile and its RGB-D one in the depth configuration; view names the kind as {}."""
    intrinsics, base = sim.intrinsics(name), rigs.pose_frame(parent, mount)
    rgb = rigs.camera(name, view.format("RGB") + ".", intrinsics, base)
    rgbd = rigs.camera(name, view.format("RGB-D") + ".", intrinsics, base, sim._camera(name).get_clipping_range())
    return rgb, rgbd


def main():
    sim = RoboDojoSim()
    sim.reset(sim.default_task, 0)
    x5 = runtime() / "Assets/Robots/x5"
    source = rigs.urdf_joints(x5 / "X5A.urdf")
    devices = {"world": rigs.world("World time and waits of a bimanual tabletop station.")}
    files, depth, by_goals, hexashell = {}, {}, {}, {}
    for side in ("left", "right"):
        robot = sim._actuators[side][0]
        lower, upper = map(float, robot.gripper_scale)
        flange = link(sim, side, "link6")
        base = rigs.pose_frame("world:base", link(sim, side, "base_link"))
        # The standard devices, basic's, take targets on topics; the goals configuration's take goals.
        devices[f"{side}_arm"], by_goals[f"{side}_arm"] = arm(side, base, sim.period), arm(side, base, sim.period, True)
        devices[f"{side}_gripper"], by_goals[f"{side}_gripper"] = gripper(side), gripper(side, True)
        hexashell[f"{side}_arm"], hexashell[f"{side}_gripper"] = hexa_devices(side, base, sim.period)
        files[f"devices/{side}_arm/arm.urdf"] = rigs.source_arm(
            source, [f"joint{i}" for i in range(1, 7)], f"x5_{side}_arm",
            "RoboDojo ARX X5 arm from Assets/Robots/x5/X5A.urdf: base_link..link6; flange is "
            "the link6 frame.", velocity=sim._limits[side][2] / sim.period)
        files[f"devices/{side}_gripper/gripper.urdf"] = rigs.source_gripper(
            source, f"{side}_gripper", ["joint7", "joint8"], lower, upper, f"x5_{side}_gripper",
            f"RoboDojo ARX X5 {side} parallel gripper on the link6 flange. {side}_gripper is a "
            "geometry-less virtual drive joint carrying the native normalized opening (0 closed, "
            f"1 open); both fingers mimic it as {lower} + {upper - lower} m per unit, upstream's "
            "gripper_scale. Closed targets lie below the finger stop to squeeze an object.")
        position, quaternion = sim.camera_pose(f"{side}_camera")
        optical = rigs.transform(position, rigs.quat_matrix(quaternion))
        devices[f"{side}_camera"], depth[f"{side}_camera"] = camera(
            sim, f"{side}_camera", f"D435 {{}} camera on the {side} wrist", f"{side}_arm:flange",
            rigs.relative(flange, optical))
    position, quaternion = sim.camera_pose("head_camera")
    devices["head_camera"], depth["head_camera"] = camera(
        sim, "head_camera", "Gemini 345Lg {} head camera fixed above the table", "world:base",
        rigs.transform(position, rigs.quat_matrix(quaternion)))
    order = ["world", "left_arm", "left_gripper", "right_arm", "right_gripper",
             "head_camera", "left_camera", "right_camera"]
    rigs.write_rig(ROOT / "catalog/robots/robodojo/robodojo-arx-x5",
                   rigs.workspace("robodojo-arx-x5", "RoboDojo dual ARX X5", "arm", "ARX X5 (dual)"),
                   {name: devices[name] for name in order}, files,
                   # basic names the standard devices; depth is basic with RGB-D cameras, and v10 basic with a
                   # library in the workspace.
                   {"basic": {}, "depth": depth, "goals": by_goals, "hexashell": hexashell, "v10": {}})
    print("rig written", flush=True)
    np.set_printoptions(precision=4)
    sim.close()


if __name__ == "__main__":
    main()
