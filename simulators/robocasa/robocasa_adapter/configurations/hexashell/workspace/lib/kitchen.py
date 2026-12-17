"""Moving this mobile manipulator by its devices' goals: the arm's hand along lines and arcs, the gripper, the base
and the lift, with the checks to make before a motion and the readings to take after it.

Poses are of gripper/tcp in arm/base, as the arm's move takes them: +z points from the wrist out between the
fingers, which close along x. Base poses are [x, y, yaw] in base/odom, the base's frame where it started. An
upright frame, x forward, y left and z up, is base:base, the base's frame where it stands now; to_odom and
from_odom carry a point between it and base/odom, which stays put while the base drives. Every motion returns its
goal's result, a dict whose stop_reason says how it ended, and never raises for a motion that stopped short:
read the result. The motions and their numbers are HexaShell's (https://github.com/HexaFuture/HexaShell, Apache
License 2.0).
"""
import math

import numpy as np
from scipy.spatial.transform import Rotation

from kinex import RPCError, device, lib, pose, world

# The fingers' travel (m), and a light hold's ease: the fingers are set this share of it under where they stopped.
STROKE_M, LIGHT_EASE = .08, .05
# A way is checked for reach every this far (m, rad), and an arc is sent as poses every ARC_STEP (rad).
CHECK_M, CHECK_RAD, ARC_STEP = .05, .25, math.radians(3.)
# rim_pick: the hand comes down from this far above the pinch point at this speed; fingers closed to less than
# RIM_EMPTY_M hold nothing, and a second try pinches RIM_RETRY_OUT_M nearer the rim's edge. The dish is to lie
# within RIM_FACE of the base's heading, and a base RIM_STAND_M from its middle reaches it.
RIM_ABOVE_M, RIM_DOWN_SPEED, RIM_EMPTY_M, RIM_RETRY_OUT_M = .10, .05, .008, .007
RIM_FACE, RIM_STAND_M = math.radians(50.), .6
# The elbow's joint (robot0_joint4) where the arm is straight (rad), and the arm's motor torque limits (N m).
ELBOW_STRAIGHT, TORQUE_LIMITS = -.466, (80., 80., 80., 80., 80., 12., 12.)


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


def hand_rotation(pitch_deg: float, yaw_deg: float, roll_deg: float = 0.) -> list:
    """The orientation [qx, qy, qz, qw] of gripper/tcp, in an upright frame, of a hand that points pitch_deg below
    level (0 level, 90 straight down) with heading yaw_deg (0 along +x, 90 along +y) and its fingers turned
    roll_deg about the pointing direction. At roll 0 the fingers close along the level line across the heading;
    pointing straight down, they close across the heading yaw_deg (at yaw 0 along y).

    Example: quat = lib.kitchen.hand_rotation(90, 0)
    """
    tool = Rotation.from_euler("ZYX", [yaw_deg, pitch_deg, roll_deg], degrees=True).as_matrix()
    # tool columns are the approach, the finger line and their cross product; the TCP's are x fingers, z approach
    return [float(v) for v in Rotation.from_matrix(np.c_[tool[:, 1], tool[:, 2], tool[:, 0]]).as_quat()]


async def tcp(frame: str = "arm:base"):
    """The measured pose of gripper/tcp in frame, a RigidTransform.

    Example: now = await lib.kitchen.tcp()
    """
    return await lib.frames.lookup_transform(frame, "gripper:tcp")


async def in_arm(target, frame: str = "base:base") -> list:
    """A pose of frame as [x, y, z, qx, qy, qz, qw] in arm/base, where the lift now stands: what move takes.

    Example: goal = await lib.kitchen.in_arm([.6, 0., .3, *lib.kitchen.hand_rotation(90, 0)])
    """
    return _seven(await lib.frames.lookup_transform("arm:base", frame) * pose(target))


async def reachable(target, straight: bool = True) -> dict:
    """Whether the arm can put gripper/tcp at target (a pose in arm/base) from where it is, without moving:
    {reachable, reason, at, elbow_bend_rad}. The arm's inverse kinematics is solved from its joints now, and with
    straight also every 0.05 m of the straight line there, since a move follows that line. reason is out_of_reach,
    posture_change (only a distant posture gets there: go home first) or not_found, and at the share of the line
    where the search failed. elbow_bend_rad is how far short of straight the elbow would end: under 0.26 a move
    there stops as stretched, and under 0.87 it slows. Nothing checks for obstacles.

    Example: ok = (await lib.kitchen.reachable(goal))["reachable"]
    """
    arm = lib.kinematics.joint_model("arm")
    state = await device("arm").topic("joint_state").next()
    tool = await lib.frames.lookup_transform("arm:flange", "gripper:tcp")
    start, goal = arm.fk(state.position) * tool, pose(target)
    turn = (goal.rotation * start.rotation.inv()).as_rotvec()
    distance = float(np.linalg.norm(goal.translation - start.translation))
    count = max(1, math.ceil(max(distance / CHECK_M, float(np.linalg.norm(turn)) / CHECK_RAD))) if straight else 1
    joints = np.asarray(state.position, dtype=float)
    for index in range(1, count + 1):
        share = index / count
        way = pose(np.r_[start.translation + share * (goal.translation - start.translation),
                         (Rotation.from_rotvec(share * turn) * start.rotation).as_quat()])
        try:
            joints = arm.ik(way * tool.inv(), joints)
        except lib.kinematics.IKError as error:
            return {"reachable": False, "reason": (getattr(error, "details", None) or {}).get("reason", "not_found"),
                    "at": share, "elbow_bend_rad": None}
    return {"reachable": True, "reason": None, "at": 1., "elbow_bend_rad": float(ELBOW_STRAIGHT - joints[3])}


async def move(target, speed_m_s: float | None = None, check: bool = True) -> dict:
    """Move gripper/tcp in a straight line to target, a pose in arm/base, turning the hand on the way: the arm's
    move result. With check, a pose the arm cannot reach is not tried: the result is {stop_reason: "unreachable",
    reason, at} and nothing moves. speed_m_s is 0.01 to 0.25, the default. stop_reason reached is the only
    success; blocked means the hand presses on something, short that it came to rest off the pose, strained or
    stretched that the arm gave way: drive the base closer rather than sending the same pose again.

    Example: result = await lib.kitchen.move(goal, speed_m_s=.05)
    """
    if check:
        found = await reachable(target)
        if not found["reachable"]:
            return {"stop_reason": "unreachable", "reason": found["reason"], "at": found["at"], "steps": 0}
    return await _goal("arm", "move", pose=_seven(target), speed_m_s=speed_m_s)


async def move_by(offset, speed_m_s: float | None = None, frame: str = "arm:base", check: bool = True) -> dict:
    """Move gripper/tcp by offset, [dx, dy, dz] along the axes of frame, keeping the hand's orientation: the
    arm's move result. frame base:base moves along forward, left and up.

    Example: result = await lib.kitchen.move_by([0., 0., .1], frame="base:base")
    """
    now = await tcp()
    shift = (await lib.frames.lookup_transform("arm:base", frame)).rotation.apply(np.asarray(offset, dtype=float))
    return await move(np.r_[now.translation + shift, now.rotation.as_quat()], speed_m_s, check)


async def arc(center, angle_rad: float, axis=(0., 0., 1.), speed_m_s: float | None = None) -> dict:
    """Swing gripper/tcp by angle_rad around the line through center along axis (both in arm/base), the hand
    turning with it by the same angle about the same axis: the way of a handle about its hinge. + is
    counter-clockwise seen from the axis's tip; at most pi at a time. The arm's move result.

    Example: result = await lib.kitchen.arc(hinge, math.radians(30))
    """
    if not 0 < abs(angle_rad) <= math.pi:
        raise ValueError("angle_rad is between -pi and pi, not 0")
    axis, center = np.asarray(axis, dtype=float), np.asarray(center, dtype=float)
    axis = axis / np.linalg.norm(axis)
    now = await tcp()
    count = max(1, math.ceil(abs(angle_rad) / ARC_STEP))
    poses = []
    for index in range(1, count + 1):
        turn = Rotation.from_rotvec(axis * angle_rad * index / count)
        poses.append([float(v) for v in np.r_[center + turn.apply(now.translation - center),
                                              (turn * now.rotation).as_quat()]])
    return await _goal("arm", "move", poses=poses, speed_m_s=speed_m_s)


async def push(center, angle_rad: float, axis=(0., 0., 1.), direction=None, press_m: float | None = None,
               tilt_rad: float | None = None) -> dict:
    """Push a hinged part the hand touches (a lid, a head, a door's free edge) up to angle_rad around its hinge,
    the line through center along axis in arm/base, without holding it: the arm's push result. direction is the
    way to push in arm/base; without it, along the hand's circle about the hinge.

    Example: result = await lib.kitchen.push(hinge, math.radians(-60), axis=[0., 1., 0.])
    """
    return await _goal("arm", "push", center=[float(v) for v in center], axis=[float(v) for v in axis],
                       angle_rad=float(angle_rad), direction=None if direction is None else [float(v) for v in direction],
                       press_m=press_m, tilt_rad=tilt_rad)


async def home(speed_m_s: float | None = None) -> dict:
    """Bring the arm back to its home posture along its joints' straight line, so the hand's way curves and no
    joint leaves its travel: the arm's move result. The gripper stays as it is. Near an open door or drawer, move
    the hand clear first: the way home sweeps.

    Example: await lib.kitchen.home()
    """
    arm = lib.kinematics.joint_model("arm")
    state = await device("arm").topic("joint_state").next()
    tool = await lib.frames.lookup_transform("arm:flange", "gripper:tcp")
    start = np.asarray(state.position, dtype=float)
    goal = np.array([device("arm").profile["home"][name] for name in arm.names])
    count = max(1, math.ceil(float(np.abs(goal - start).max()) / .05))
    poses = [_seven(arm.fk(start + (goal - start) * index / count) * tool) for index in range(1, count + 1)]
    return await _goal("arm", "move", poses=poses, speed_m_s=speed_m_s)


async def grasp(light: bool = False) -> dict:
    """Close the fingers: the gripper's grasp result, whose holding says whether they stopped on something and
    width_m how far apart. With light, fingers that hold are then set a little under where they stopped, a light
    hold: small soft things squeezed hard slide out along the fingers as they are carried; rigid ones held lightly
    turn and slip, so close on those without it. light_gap_m is the gap set, None when the thing was too thin to
    ease or came out.

    Example: got = await lib.kitchen.grasp(); held = got["holding"]
    """
    result = await _goal("gripper", "grasp")
    if not light or not result.get("holding"):
        return result
    ease = math.floor((result["width_m"] / STROKE_M - LIGHT_EASE) * 10. + 1e-6) / 10.
    if ease < .1:
        return {**result, "light_gap_m": None}
    eased = await _goal("gripper", "release", opening=ease)
    return {**eased, "steps": result["steps"] + eased["steps"],
            "light_gap_m": ease * STROKE_M if eased["holding"] else None}


async def release(opening: float = 1.) -> dict:
    """Set the fingers to an opening, 0 closed to 1 fully open (0.08 m between the pads): the gripper's release
    result. With something in the hand over nothing, it drops where it is.

    Example: await lib.kitchen.release()
    """
    return await _goal("gripper", "release", opening=float(opening))


async def grasped() -> bool:
    """Whether the fingers hold something now: false once what they held slipped out.

    Example: if not await lib.kitchen.grasped(): ...
    """
    return bool((await device("gripper").topic("grasped").next()).data)


async def base_pose() -> list:
    """The base's measured pose [x, y, yaw] in base/odom.

    Example: x, y, yaw = await lib.kitchen.base_pose()
    """
    odometry = (await device("base").topic("odometry").next()).pose.pose
    return [float(odometry.position.x), float(odometry.position.y),
            2. * math.atan2(odometry.orientation.z, odometry.orientation.w)]


async def to_odom(points, frame: str = "base:base"):
    """Points of frame, as the robot stands now, in base/odom: an Nx3 array. A point so kept stays good after the
    base drives, as long as nothing moved the thing. z is the height over the base's frame.

    Example: kept = await lib.kitchen.to_odom([thing["center"]])
    """
    points = (await lib.frames.lookup_transform("base:base", frame)).apply(np.asarray(points, dtype=float).reshape(-1, 3))
    x, y, yaw = await base_pose()
    return Rotation.from_euler("z", yaw).apply(points) + [x, y, 0.]


async def from_odom(points, frame: str = "base:base"):
    """Points of base/odom in frame, as the robot stands now: an Nx3 array.

    Example: here = (await lib.kitchen.from_odom(kept, "arm:base"))[0]
    """
    x, y, yaw = await base_pose()
    points = Rotation.from_euler("z", -yaw).apply(np.asarray(points, dtype=float).reshape(-1, 3) - [x, y, 0.])
    return (await lib.frames.lookup_transform(frame, "base:base")).apply(points)


async def drive_to(x: float | None = None, y: float | None = None, yaw: float | None = None) -> dict:
    """Drive the base straight to a pose of base/odom, turning on the way; what is left out stays as it is. The
    base's drive result: blocked or pushed means it touches something. The arm keeps its pose in arm/base and a
    held thing comes along: bring the arm in before a drive, so it sweeps into nothing.

    Example: result = await lib.kitchen.drive_to(yaw=math.pi / 2)
    """
    now = await base_pose()
    return await _goal("base", "drive", pose=[float(now[i] if value is None else value)
                                              for i, value in enumerate((x, y, yaw))])


async def drive_by(forward: float = 0., left: float = 0., turn_rad: float = 0.) -> dict:
    """Drive the base from where it is: metres forward and to its left, and radians of turn (+ to the left). The
    base's drive result.

    Example: result = await lib.kitchen.drive_by(forward=.2)
    """
    x, y, yaw = await base_pose()
    return await _goal("base", "drive", pose=[x + forward * math.cos(yaw) - left * math.sin(yaw),
                                              y + forward * math.sin(yaw) + left * math.cos(yaw), yaw + turn_rad])


async def turn_about(point, turn_rad: float) -> dict:
    """Turn the base by turn_rad (+ to the left) about a floor point [x, y] of base/odom instead of about itself:
    the base and the hand go round it on circles. With the hand closed on a door's handle and the point at its
    hinge, the door swings with them. The base's drive result.

    Example: result = await lib.kitchen.turn_about((await lib.kitchen.to_odom([hinge]))[0][:2], math.radians(-80))
    """
    return await _goal("base", "drive", about=[float(point[0]), float(point[1])], turn_rad=float(turn_rad))


async def lift(height_m: float, speed_m_s: float | None = None) -> dict:
    """Move the lift, which carries the arm and the two cameras behind it, to a height (0 to 0.34 m): the torso's
    move result. The hand keeps its pose in arm/base, so it rises and sinks with the lift.

    Example: await lib.kitchen.lift(.2)
    """
    return await _goal("torso", "move", height_m=float(height_m), speed_m_s=speed_m_s)


async def state() -> dict:
    """The robot's readings now: {tcp: gripper/tcp in arm/base, tcp_upright: in base:base, elbow_bend_rad short of
    straight, torque_share: the arm's motor torques as shares of their limits, grasped, base: [x, y, yaw] in
    base/odom, lift_m, used_s and max_s of the world's time budget}.

    Example: now = await lib.kitchen.state()
    """
    arm = await device("arm").topic("joint_state").next()
    torso = await device("torso").topic("joint_state").next()
    now = await world.now()
    limits = np.array(TORQUE_LIMITS)
    return {"tcp": _seven(await tcp()), "tcp_upright": _seven(await tcp("base:base")),
            "elbow_bend_rad": float(ELBOW_STRAIGHT - arm.position[3]),
            "torque_share": [float(v) for v in np.abs(np.asarray(arm.effort, dtype=float)) / limits],
            "grasped": await grasped(), "base": await base_pose(), "lift_m": float(torso.position[0]),
            "used_s": now.used_s, "max_s": now.max_s}


async def rim_pick(place, pitch_deg: float = 45., inset_m: float = .012, under_m: float = .015, lift_m: float = .10,
                   outer: bool = False, dry_run: bool = False) -> dict:
    """Pick a round open dish (a bowl, a deep plate, a pot without handles) by the near side of its rim. place is
    [x, y, z] in base:base, a point on the dish such as its measured center at its top.

    From the depth points around it, this finds the rim's outer edge on the side facing the base, comes down at
    pitch_deg (30 to 60) with the fingers across the wall onto a point inset_m (0.004 to 0.03) inside that edge and
    under_m (0.005 to 0.03) under the rim's top, pinches the wall, once more nearer the edge if the fingers close
    on nothing, and lifts lift_m. The dish hangs level while the hand keeps that pitch and roll: carry it so, and
    set it down by moving the hand, not by turning it. The dish is to lie within 50 degrees of the base's heading,
    its middle about 0.6 m away. The result is {holding, why, rim, pinch: the point in base:base, tries, width_m,
    steps, hint: how to drive when it is out of reach}; dry_run only says where it would pinch.

    Example: got = await lib.kitchen.rim_pick(thing["center"][:2] + [thing["top_z"]])
    """
    for name, value, low, high in (("pitch_deg", pitch_deg, 30., 60.), ("inset_m", inset_m, .004, .03),
                                   ("under_m", under_m, .005, .03), ("lift_m", lift_m, 0., .25)):
        if not low <= value <= high:
            raise ValueError(f"{name} is {low:g} to {high:g}")
    place = np.asarray(place, dtype=float)
    result = {"holding": False, "why": "", "tries": 0, "steps": 0, "width_m": None}
    if not dry_run and await grasped():
        return {**result, "why": "the hand holds something: set it down and open first"}
    rim, why = lib.perception.rim_of(await lib.perception.scene(near=place), place, [0., 0.], outer)
    if rim is None:
        return {**result, "why": why}
    result["rim"] = rim
    toward = np.array(rim["toward"])
    heading = math.atan2(toward[1], toward[0])
    if abs(heading) > RIM_FACE:
        return {**result, "why": f"the dish is {abs(math.degrees(heading)):.0f} degrees to the "
                                 f"{'left' if heading > 0 else 'right'} of the base's heading: turn the base toward it",
                "hint": {"turn_rad": heading}}
    quat = hand_rotation(pitch_deg, math.degrees(heading), 90.)
    to_arm = await lib.frames.lookup_transform("arm:base", "base:base")

    def pinch_at(inset):
        return np.array([rim["edge"][0] + toward[0] * inset, rim["edge"][1] + toward[1] * inset, rim["top"] - under_m])

    def goal(point):
        return _seven(to_arm * pose(np.r_[point, quat]))
    first = pinch_at(inset_m)
    result["pinch"] = [float(v) for v in first]
    above = [0., 0., RIM_ABOVE_M]
    for point in (first + above, first, first + [0., 0., lift_m]):
        found = await reachable(goal(point), straight=False)
        if not found["reachable"]:
            ahead, aside = rim["center"]
            return {**result, "why": f"out of reach ({found['reason']}) at {[round(float(v), 3) for v in point]}",
                    "hint": {"forward": ahead - RIM_STAND_M, "left": aside}}
    if dry_run:
        return result
    insets = [inset_m] + ([inset_m - RIM_RETRY_OUT_M] if inset_m - RIM_RETRY_OUT_M >= .004 else [])
    for inset in insets:
        point = pinch_at(inset)
        result.update(pinch=[float(v) for v in point], tries=result["tries"] + 1)
        opened, moved = await _both(release(), move(goal(point + above)))
        down = await move(goal(point), speed_m_s=RIM_DOWN_SPEED)
        result["steps"] += opened["steps"] + moved["steps"] + down["steps"]
        if down["stop_reason"] != "reached" and down.get("position_error_m", 0.) > .015:
            result["steps"] += (await move_by(above, frame="base:base"))["steps"]
            return {**result, "why": f"the fingers met something {100 * down['position_error_m']:.1f} cm short of the "
                                     "pinch point on the way down (the rim's top, the contents or a neighbour)"}
        closed = await grasp()
        result["steps"] += closed["steps"]
        if closed["holding"] and closed["width_m"] >= RIM_EMPTY_M:
            result["width_m"] = closed["width_m"]
            break
        result["why"] = (f"the fingers closed on {100 * closed['width_m']:.1f} cm, nothing between them, at "
                         f"{100 * inset:.1f} cm in from the rim's edge")
        result["steps"] += (await release())["steps"] + (await move_by(above, frame="base:base"))["steps"]
    if result["width_m"] is None:
        return result
    if lift_m > 0:
        result["steps"] += (await move_by([0., 0., lift_m], frame="base:base"))["steps"]
    holding = await grasped()
    return {**result, "holding": holding, "why": "" if holding else "it slipped out on the lift"}


async def _both(first, second):
    """Two devices' motions at once: their results."""
    import asyncio
    return await asyncio.gather(first, second)
