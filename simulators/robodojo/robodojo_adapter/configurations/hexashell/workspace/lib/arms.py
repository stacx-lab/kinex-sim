"""Moving this station's two arms and grippers by their goals: a hand to a pose on a line or a swing, both hands at
once, home, and the grippers, with the plan to ask for before a motion and the readings to take after it.

A pose is of <arm>_gripper/tcp, the middle between the finger pads: its +x points from the wrist out between the
fingers, which close along its y. Targets are given in a frame, world:base by default: the table's frame, x across
the table to the robot's right, y away from the robot, z up, the table top at z 0.765; the arms' bases stand on
it at x -0.30 (left) and +0.30 (right), y -0.45. arm is "left" or "right". Every motion returns its goal's result,
a dict whose stop_reason says how it ended, and never raises for a motion that stopped short: read the result. The
motions and their numbers are HexaShell's (https://github.com/HexaFuture/HexaShell, Apache License 2.0).
"""
import asyncio
import math

import numpy as np
from scipy.spatial.transform import Rotation

from kinex import RPCError, device, lib, pose, world

ARMS = ("left", "right")
MOVE_OPTIONS = ("path", "gentle", "contact", "symmetric")


async def _goal(name, action, **fields):
    """A device's goal, awaited: its result, also when the device aborted it (stop_reason says why)."""
    try:
        return await device(name).action(action)(**{key: value for key, value in fields.items() if value is not None})
    except RPCError as error:
        result = (error.details or {}).get("result")
        if error.code in ("goal_aborted", "goal_canceled") and isinstance(result, dict) and "stop_reason" in result:
            return {**result, "message": str(error)}
        raise


def _seven(value):
    transform = pose(value)
    return [float(v) for v in np.r_[transform.translation, transform.rotation.as_quat()]]


def _arm(arm):
    if arm not in ARMS:
        raise ValueError('arm is "left" or "right"')
    return arm


def hand_rotation(pitch_deg: float, yaw_deg: float, roll_deg: float = 0.) -> list:
    """The orientation [qx, qy, qz, qw] in world:base of a hand that points pitch_deg below level (0 level, 90
    straight down) with heading yaw_deg (0 away from the robot, along +y; +90 towards the robot's left, along -x)
    and its fingers turned roll_deg about the pointing direction. Pointing straight down, yaw alone sets how the
    fingers lie: they close along the line at yaw_deg from +x, counter-clockwise seen from above. Both arms start
    level and pointing away, (0, 0, 0).

    Example: quat = lib.arms.hand_rotation(90, 0)
    """
    return [float(v) for v in Rotation.from_euler("ZYX", [90. + yaw_deg, pitch_deg, roll_deg], degrees=True).as_quat()]


def hand_angles(quat) -> list:
    """[pitch_deg, yaw_deg, roll_deg] of a hand's orientation in world:base, as hand_rotation takes them; pointing
    straight down or up, the whole turn about the vertical is the yaw and the roll 0.

    Example: pitch, yaw, roll = lib.arms.hand_angles((await lib.arms.tcp("left")).rotation.as_quat())
    """
    rot = Rotation.from_quat(quat).as_matrix()
    point = rot[:, 0]
    pitch = math.degrees(math.asin(max(-1., min(1., -float(point[2])))))
    if math.hypot(point[0], point[1]) < math.sin(math.radians(1.)):
        return [pitch, (math.degrees(math.atan2(-rot[1, 1], -rot[0, 1])) + 180.) % 360. - 180., 0.]
    yaw = math.degrees(math.atan2(point[1], point[0])) - 90.
    rest = Rotation.from_euler("ZY", [90. + yaw, pitch], degrees=True).as_matrix().T @ rot
    return [pitch, (yaw + 180.) % 360. - 180., math.degrees(math.atan2(rest[2, 1], rest[1, 1]))]


async def tcp(arm: str, frame: str = "world:base"):
    """The measured pose of an arm's gripper/tcp in frame, a RigidTransform.

    Example: now = await lib.arms.tcp("left")
    """
    return await lib.frames.lookup_transform(frame, f"{_arm(arm)}_gripper:tcp")


async def in_arm(arm: str, target, frame: str = "world:base") -> list:
    """A pose of frame as [x, y, z, qx, qy, qz, qw] in the arm's base, as its move and its plan take it.

    Example: goal = await lib.arms.in_arm("left", [-.2, -.2, .85, *lib.arms.hand_rotation(90, 0)])
    """
    return _seven(await lib.frames.lookup_transform(f"{_arm(arm)}_arm:base", frame) * pose(target))


def _options(options):
    unknown = set(options) - set(MOVE_OPTIONS)
    if unknown:
        raise ValueError(f"a move's options are {', '.join(MOVE_OPTIONS)}, not {sorted(unknown)}")
    return {key: value for key, value in options.items() if value not in (None, False)}


async def plan(arm: str, target, frame: str = "world:base", **options) -> dict:
    """What a move of the arm to target, a pose in frame, would do, without moving: the arm's plan reply.
    reachable says whether it can be done, reason why not, and nearby the reachable poses near it (each a
    change, lowest_height, height, pitch, yaw or other_arm, and its pose in the arm's base, which move takes with
    frame "<arm>_arm:base"). A reachable plan gives path, steps, the pose the hand would end at, raised_m, flipped,
    near_miss and near_other_arm. options are move's: path, gentle, contact, symmetric. Nothing checks the way for
    objects: only the arm's own reach, the table and the other arm.

    Example: ok = (await lib.arms.plan("left", goal))["reachable"]
    """
    return await device(f"{_arm(arm)}_arm").service("plan")(pose=await in_arm(arm, target, frame), **_options(options))


async def move(arm: str, target, frame: str = "world:base", **options) -> dict:
    """Move an arm's gripper/tcp to target, a pose in frame: the arm's move result. stop_reason reached is the
    success; unreachable means nothing moved, with reason and nearby; stalled, that it stopped against
    something on the way; blocked, that it ended behind its command, held the way held says; dropped, that what it
    held slipped out. Options: path "auto" (a straight line, else a joint swing close to it), "line" or "swing"
    (any curve: it can sweep things); gentle=True for loads that slip or swing when moved fast; contact=True for a
    press, a push or an insertion meant to meet resistance, which is not stopped early; symmetric=True lets an
    open gripper pointing straight down arrive with its fingers half a turn round, the same grasp, when that is
    nearer (the result's flipped says so: the wrist camera then sees upside down).

    Example: result = await lib.arms.move("left", [-.2, -.2, .85, *lib.arms.hand_rotation(90, 0)])
    """
    return await _goal(f"{_arm(arm)}_arm", "move", pose=await in_arm(arm, target, frame), **_options(options))


async def move_by(arm: str, offset, frame: str = "world:base", **options) -> dict:
    """Move an arm's gripper/tcp by offset, [dx, dy, dz] along the axes of frame, keeping the hand's orientation:
    the arm's move result.

    Example: result = await lib.arms.move_by("left", [0., 0., .08])
    """
    now = await tcp(arm, frame)
    return await move(arm, np.r_[now.translation + np.asarray(offset, dtype=float), now.rotation.as_quat()], frame,
                      **options)


async def both(left=None, right=None, frame: str = "world:base", together: bool = False, **options) -> dict:
    """Move both arms in the same steps, each to its target, a pose in frame, or None to leave it: {left, right}
    with each arm's move result. It costs the steps of the longer motion, not their sum. together stretches the
    shorter motion so that both start and end in the same step, as two hands carrying one thing must, and stops
    either arm when the other stops early. Both moves are planned first: when one is unreachable or the arms would
    meet on the way, nothing moves and the result is {stop_reason: "unreachable", left, right, clash}, with each
    arm's plan.

    Example: got = await lib.arms.both(left=pose_l, right=pose_r, together=True)
    """
    targets = {arm: target for arm, target in (("left", left), ("right", right)) if target is not None}
    if not targets:
        raise ValueError("both needs a target for at least one arm")
    goals = {arm: {"pose": await in_arm(arm, target, frame), **_options(options)} for arm, target in targets.items()}
    if len(goals) == 1:
        (arm, goal), = goals.items()
        return {arm: await _goal(f"{arm}_arm", "move", **goal)}
    planned = await device("left_arm").service("plan")(**goals["left"], other=goals["right"])
    plans = {"left": {key: value for key, value in planned.items() if key not in ("other", "clash")},
             "right": planned["other"]}
    if planned["clash"] or not all(plan["reachable"] for plan in plans.values()):
        return {"stop_reason": "unreachable", "clash": planned["clash"], **plans}
    if together:
        steps = max(plan["steps"] for plan in plans.values()) - 2  # a plan's steps count two to settle
        goals = {arm: {**goal, "steps": steps, "together": True} for arm, goal in goals.items()}
    results = await asyncio.gather(*(_goal(f"{arm}_arm", "move", **goal) for arm, goal in goals.items()))
    return dict(zip(goals, results))


async def home(arm: str = "both") -> dict:
    """Bring an arm, or both at once, back to where it started: {left, right} with each arm's home result. An arm
    below its start height lifts first; then its joints swing home, the hand on a curve. The grippers stay as they
    are.

    Example: await lib.arms.home()
    """
    arms = ARMS if arm == "both" else (_arm(arm),)
    results = await asyncio.gather(*(_goal(f"{side}_arm", "home") for side in arms))
    return dict(zip(arms, results))


async def grasp(arm: str) -> dict:
    """Close an arm's gripper: its grasp result. holding says whether the fingers stopped on something, width_m
    about how wide it is, and fingers_blocked that they hardly closed: pressed on the table, or around something
    as wide as the open gripper. A closed gripper keeps squeezing while the arm moves.

    Example: got = await lib.arms.grasp("left"); held = got["holding"]
    """
    return await _goal(f"{_arm(arm)}_gripper", "grasp")


async def release(arm: str, opening: float = 1.) -> dict:
    """Set an arm's gripper to an opening, 0 closed to 1 fully open (0.089 m between the pads): its release result.
    stop_reason caught means the fingers opened short and may still be on what they held: back off a little the
    way the hand came in, then open again.

    Example: await lib.arms.release("left")
    """
    return await _goal(f"{_arm(arm)}_gripper", "release", opening=float(opening))


async def grasped(arm: str) -> bool:
    """Whether an arm's gripper holds what a close caught: false once it has slipped out.

    Example: if not await lib.arms.grasped("left"): ...
    """
    return bool((await device(f"{_arm(arm)}_gripper").topic("grasped").next()).data)


async def state() -> dict:
    """Both arms' readings now: {left, right}, each {tcp: gripper/tcp in world:base, angles: [pitch_deg, yaw_deg,
    roll_deg] of the hand, joints, opening: the gripper's measured opening (0 to 1), grasped}, and used_s and
    max_s of the world's time budget.

    Example: now = await lib.arms.state()
    """
    out = {}
    for arm in ARMS:
        at = await tcp(arm)
        joints = await device(f"{arm}_arm").topic("joint_state").next()
        opening = await device(f"{arm}_gripper").topic("joint_state").next()
        out[arm] = {"tcp": _seven(at), "angles": hand_angles(at.rotation.as_quat()),
                    "joints": [float(v) for v in joints.position], "opening": float(opening.position[0]),
                    "grasped": await grasped(arm)}
    now = await world.now()
    return {**out, "used_s": now.used_s, "max_s": now.max_s}
