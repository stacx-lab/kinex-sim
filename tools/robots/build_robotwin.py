"""Measure the RoboTwin ALOHA AgileX rig and write simulators/robotwin/rigs/robotwin-aloha-agilex.

Chains come from the embodiment URDF; mounts, wrist cameras and the TCP are measured in the live SAPIEN scene. Each
configuration's profile changes follow from the standard devices (configurations). Run after
`kinex-sim prepare robotwin`:
    pixi run --frozen -e robotwin python tools/robots/build_robotwin.py
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "simulators/robotwin"), str(Path(__file__).parent)]

import rigs  # noqa: E402
from robotwin_adapter.backend import RoboTwinSim, runtime  # noqa: E402
from robotwin_adapter.configurations.basic.configuration import OPTICAL, pose_matrix  # noqa: E402
from robotwin_adapter.configurations.goal import mover  # noqa: E402
from robotwin_adapter.configurations.goal.configuration import JSON  # noqa: E402

PREFIX = {"left": "fl", "right": "fr"}

ARM = "ARX5 six-joint {side} arm of an ALOHA AgileX. Its URDF joint limits, +/-10 rad, are placeholders."
GRIPPER = ("ALOHA AgileX {side} parallel two-finger gripper. A closed target squeezes past the finger stop. The TCP "
           "approaches along +x.")
# What the goal configuration's goals do (robotwin_adapter.configurations.goal.mover), each a Json action's objects, and how a device
# takes them beside its targets.
GOAL_ARM = " It is moved by goals of {side}_gripper/tcp, which it reaches through its joints."
LATEST = " A new goal or target replaces this device's command."
ENDS = "A newer goal or a stop ends it."
MOVE = (
    "Move {side}_gripper/tcp to a pose through the arm's joints: {{pose: [x, y, z, qx, qy, qz, qw] of "
    "{side}_gripper/tcp in {side}_arm/base, arrive: true or false (true by default), contact: true or false (false by "
    "default)}}. The arm solves the pose once "
    "for its joints by inverse kinematics, from the joints it has, its usual posture and its home, preferring a "
    "posture within the joint ranges it usually works in. Where it cannot take the pose's orientation it turns the "
    "hand about its approach axis (free roll) or keeps the TCP's position alone (position), and its result says so; "
    f"no posture that puts the TCP within {mover.REACH_M:g} m of the pose's position, and the goal ends unreachable "
    "as it starts, moving nothing. It then moves the joints there together on a rest-to-rest quintic, as fast as "
    f"the joint that travels farthest allows within {mover.VELOCITY:g} rad/s and {mover.ACCELERATION:g} rad/s^2, "
    "the TCP on a curve, one point per {period:g} s step, and settles until its joints are within "
    f"{mover.ARRIVED_RAD:g} rad of the solution ({mover.PASSING_RAD:g} rad with arrive false, for a pose it passes "
    f"through) or gain less than {mover.GAIN_RAD:g} rad, at most {mover.SETTLE_TRIES * mover.SETTLE_STEPS} steps. "
    "It does not stop for contact: it presses on for the motion's time. Nothing checks the way for obstacles, the "
    "table or the other arm. Result: {{stop_reason: done | blocked (settling ended with a joint still more than "
    f"{mover.PASSING_RAD:g} rad from the solution) | unreachable | ended | invalid, pose of the TCP, position_error_m, "
    "orientation_error_rad, ik: exact | free roll | position, steps}}; feedback: the errors and steps. A blocked goal "
    "aborts, and succeeds when it declared contact: an approach or a press meant to meet an object or the table, as "
    "a gripper's final approach. The arm "
    f"holds the solution on success and its measured joints if blocked or ended. {ENDS} The "
    "workspace library kinex.lib.mover moves both arms and the grippers through poses in world:base in one call.")
GRASP = (f"Close the fingers and keep squeezing: {{}}, no fields. The goal succeeds once the fingers have closed "
         f"(reached: nothing is between them) or have stopped short (stalled, as on an object), and aborts if they "
         f"are still moving after {mover.GRIP_STEPS} steps (late). Result: {{stop_reason: reached | stalled | late | "
         f"ended, opening, steps}}, opening as joint_state gives it; feedback: opening and steps. {ENDS}")
RELEASE = (f"Open the fingers: {{opening}}, a grip joint position, fully open by default. The goal succeeds once the "
           f"opening is reached and aborts when the fingers stall or are still moving after {mover.GRIP_STEPS} steps "
           f"(late). Result and feedback: as grasp's. {ENDS}")


def arm_urdf(source, side):
    p = PREFIX[side]
    return rigs.source_arm(source, [f"{p}_joint{i}" for i in range(1, 7)], f"aloha_{side}_arm",
                           f"RoboTwin ALOHA AgileX {side} ARX5 arm from arx5_description_isaac.urdf: "
                           f"{p}_base_link..{p}_link6; flange is the {p}_link6 frame.")


def gripper_urdf(source, side, lower, upper):
    p, name = PREFIX[side], f"{side}_gripper"
    return rigs.source_gripper(
        source, name, [f"{p}_joint7", f"{p}_joint8"], lower, upper, f"aloha_{side}_gripper",
        f"RoboTwin ALOHA AgileX {side} parallel gripper on the {p}_link6 flange. {name} is a "
        f"geometry-less virtual drive joint carrying the native normalized opening (0 closed, "
        f"1 open); both fingers mimic it as {lower} + {upper - lower} m per unit, upstream's "
        f"gripper_scale. Closed targets lie below the finger stop to squeeze an object.")


def arm(side, base, period, goal=False):
    """An arm, moved by joint targets, and in the goal configuration by move goals too; base is its base's frame."""
    profile = rigs.joint(f"{side}_arm", ARM.format(side=side) + (GOAL_ARM.format(side=side) + LATEST if goal else ""),
                         [f"{PREFIX[side]}_joint{i}" for i in range(1, 7)], [0.0] * 6, base, tip_pose=goal)
    return rigs.action(profile, "move", JSON, MOVE.format(side=side, period=period)) if goal else profile


def gripper(side, tcp, goal=False):
    """A gripper, commanded by grip targets, and in the goal configuration by grasp and release goals too; tcp is its
    TCP's frame."""
    profile = rigs.gripper(f"{side}_gripper", GRIPPER.format(side=side) + (LATEST if goal else ""), f"{side}_gripper",
                           rigs.frame(f"{side}_arm:flange", (0, 0, 0), (0, 0, 0, 1)), tcp)
    for name, text in (("grasp", GRASP), ("release", RELEASE)) if goal else ():
        rigs.action(profile, name, JSON, text)
    return profile


def configurations(devices, period):
    """The profiles each configuration changes, by device, from the standard devices: basic changes none, so only
    goal's, which gives the arms and grippers their goals beside their targets."""
    goal = {}
    for side in ("left", "right"):
        goal[f"{side}_arm"] = arm(side, devices[f"{side}_arm"]["frames"]["base"], period, True)
        goal[f"{side}_gripper"] = gripper(side, devices[f"{side}_gripper"]["frames"]["tcp"], True)
    return {"goal": goal}


def main():
    sim = RoboTwinSim()
    sim.reset(sim.default_task, 0)
    robot = sim.env.robot
    root = runtime()
    urdf = root / "assets/embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf"
    source = rigs.urdf_joints(urdf)
    devices = {"world": rigs.world("World time and waits of a bimanual tabletop station.")}
    files = {}
    sim.env._update_render()
    for side in ("left", "right"):
        p = PREFIX[side]
        entity = getattr(robot, f"{side}_entity")
        flange = pose_matrix(entity.find_link_by_name(f"{p}_link6").get_pose())
        base = pose_matrix(entity.find_link_by_name(f"{p}_base_link").get_pose())
        devices[f"{side}_arm"] = arm(side, rigs.pose_frame("world:base", base), sim.period)
        lower, upper = map(float, getattr(robot, f"{side}_gripper_scale"))
        tcp = getattr(robot, f"get_{side}_tcp_pose")()
        tcp = rigs.relative(flange, rigs.transform(tcp[:3], rigs.quat_matrix(tcp[3:])))
        devices[f"{side}_gripper"] = gripper(side, rigs.pose_frame(f"{side}_gripper:base", tcp))
        files[f"devices/{side}_arm/arm.urdf"] = arm_urdf(source, side)
        files[f"devices/{side}_gripper/gripper.urdf"] = gripper_urdf(source, side, lower, upper)
        camera = sim._camera(f"{side}_camera")
        optical = pose_matrix(camera.get_global_pose())
        optical[:3, :3] = optical[:3, :3] @ OPTICAL
        devices[f"{side}_camera"] = rigs.camera(
            f"{side}_camera",
            f"D435 RGB-D camera on the {side} wrist.", sim.intrinsics(f"{side}_camera"),
            rigs.pose_frame(f"{side}_arm:flange", rigs.relative(flange, optical)),
            (camera.get_near(), camera.get_far()))
    camera = sim._camera("head_camera")
    optical = pose_matrix(camera.get_global_pose())
    optical[:3, :3] = optical[:3, :3] @ OPTICAL
    devices["head_camera"] = rigs.camera(
        "head_camera",
        "D435 RGB-D head camera fixed above the table.", sim.intrinsics("head_camera"),
        rigs.pose_frame("world:base", optical), (camera.get_near(), camera.get_far()))
    order = ["world", "left_arm", "left_gripper", "right_arm", "right_gripper",
             "head_camera", "left_camera", "right_camera"]
    rigs.write_rig(ROOT / "simulators/robotwin/rigs/robotwin-aloha-agilex",
                   rigs.workspace("robotwin-aloha-agilex", "RoboTwin ALOHA AgileX", "arm",
                                  "ALOHA AgileX (dual ARX5)"),
                   {name: devices[name] for name in order}, files,
                   configurations=configurations(devices, sim.period), adapter=ROOT / "simulators/robotwin/robotwin_adapter")
    sim.close()


if __name__ == "__main__":
    main()
