"""Both arms and grippers through tool poses in world:base in one call, by the arms' move goals and the grippers'
grasp and release goals: the Programmable System 1 study's tool-point mover, on the arms of this configuration.

A pose is of <arm>_gripper/tcp, the middle between the finger pads, [x, y, z, qx, qy, qz, qw] in world:base (metres
and a unit quaternion): the table's frame, x to the robot's right, y away from it, z up; the arms' bases stand at
about x -0.30 (left) and +0.30 (right), y -0.42, z 0.78, and the table top is at about z 0.74. The hand points along
the TCP's +x; the fingers close along its y. move never raises for a motion that stopped short: read its report.
"""
import math
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation

from kinex import RPCError, device, lib, world

ARMS = ("left", "right")
# An opening at or below this is a close (the gripper's grasp); a wider one is a release to it.
CLOSED = 0.2
# A gripper commanded closed that stops this far above its finger stop holds something.
HOLDING_MARGIN = 0.01
MAX_POSES = 8
_commanded = {}


def _base(arm):
    frame = device(f"{arm}_arm").profile["frames"]["base"]
    return np.asarray(frame["translation_m"], dtype=float), Rotation.from_quat(frame["rotation_xyzw"])


def _in_base(arm, pose):
    """A world:base pose in <arm>_arm/base."""
    t, r = _base(arm)
    return [*r.inv().apply(np.asarray(pose[:3], dtype=float) - t).tolist(), *(r.inv() * Rotation.from_quat(pose[3:7])).as_quat().tolist()]


def _in_world(arm, pose):
    """An <arm>_arm/base pose in world:base."""
    t, r = _base(arm)
    return [*(r.apply(np.asarray(pose[:3], dtype=float)) + t).tolist(), *(r * Rotation.from_quat(pose[3:7])).as_quat().tolist()]


def _send(name, action, **fields):
    """Send a device's goal now: the Goal, already sent (sending advances no world time)."""
    return device(name).action(action)(**fields)


async def _result(goal):
    """A sent goal, awaited: its result, also when the device aborted it (stop_reason says why)."""
    try:
        return await goal
    except RPCError as error:
        result = (error.details or {}).get("result")
        if error.code in ("goal_aborted", "goal_canceled") and isinstance(result, dict) and "stop_reason" in result:
            return {**result, "message": str(error)}
        raise


def _finger_stop(arm):
    """The opening at which the gripper's fingers meet: what it reads after closing on nothing."""
    profile = device(f"{arm}_gripper").profile
    root = ElementTree.parse(Path(".kinex/devices") / f"{arm}_gripper" / profile["model"]["path"]).getroot()
    stops = []
    for joint in root.iter("joint"):
        mimic, limit = joint.find("mimic"), joint.find("limit")
        if mimic is not None and mimic.get("joint") == profile["grip"]["joint"] and limit is not None:
            multiplier, offset = float(mimic.get("multiplier", 1)), float(mimic.get("offset", 0))
            if multiplier > 0:
                stops.append((float(limit.get("lower")) - offset) / multiplier)
    return min(max(max(stops, default=0.), 0.), 1.)


async def _opening(arm):
    return float((await device(f"{arm}_gripper").topic("joint_state").next()).position[0])


async def _tcp(arm):
    transform = await lib.frames.lookup_transform("world:base", f"{arm}_gripper:tcp")
    return [round(float(v), 4) for v in (*transform.translation, *transform.rotation.as_quat())]


def _check(poses):
    if not isinstance(poses, list) or not 1 <= len(poses) <= MAX_POSES:
        raise ValueError(f"poses is a list of 1 to {MAX_POSES} entries")
    for pose in poses:
        if not isinstance(pose, dict) or set(pose) - {"left", "right", "grip"}:
            raise ValueError("an entry is {left: pose or None, right: pose or None, grip: {left, right}}")
        for arm in ARMS:
            value = pose.get(arm)
            if value is not None and (len(value) != 7 or not np.isfinite(value).all()
                                      or abs(float(np.linalg.norm(value[3:])) - 1) > 1e-2):
                raise ValueError(f"{arm}: a pose is [x, y, z, qx, qy, qz, qw] with a unit quaternion")
            opening = (pose.get("grip") or {}).get(arm)
            if opening is not None and not 0 <= float(opening) <= 1:
                raise ValueError("gripper openings are between 0 (closed) and 1 (open)")
        if all(pose.get(arm) is None and (pose.get("grip") or {}).get(arm) is None for arm in ARMS):
            raise ValueError("an entry moves an arm or sets an opening")


async def move(poses: list) -> dict:
    """Move the tool points through poses and set the grippers, entry by entry: poses is 1 to 8 entries run in order,
    each {left: pose or None, right: pose or None, grip: {left: opening or None, right: opening or None}}, poses in
    world:base (None: that arm holds still), openings 0 closed to 1 open, commanded after the arms arrive. The arms of
    one entry move together, each by its arm's move goal; they settle where a gripper acts (with them, or alone in
    the next entry) and at the call's last pose, and pass through the others. A close is the gripper's grasp, a wider
    opening its release to it.

    Returns {status: done, or "stopped at pose N: why" (unreachable: no posture reaches the pose; blocked: an arm
    failed to settle at its commanded joints; ended; gripper late or release stalled), executed: per entry run
    {left: {to: [x, y, z], short_cm, the distance left to
    the pose; ik and off_deg when the arm could not take the pose's orientation: how it was solved instead (free roll:
    turned about the approach axis; position: the position only) and the angle left}, right: ..., grip}, tcp: {left,
    right}, the tool points measured at the end in world:base, grip: {left: {command, measured, holding}, right: ...},
    holding true when a closed gripper stopped on something and false when it closed on nothing; time_s, the world
    time at the end, and left_s, what is left of the episode's time budget}.

    Example: report = await lib.mover.move([{"left": [-0.1, -0.1, 0.9, 0, 0.7071068, 0, 0.7071068], "right": None,
                                            "grip": {"left": 0.0, "right": None}}])
    """
    _check(poses)
    report = {"status": "done", "executed": []}
    for index, entry in enumerate(poses):
        grips = {arm: float(v) for arm, v in (entry.get("grip") or {}).items() if v is not None}
        last = index == len(poses) - 1
        arrive = bool(grips) or last or not any(poses[index + 1].get(arm) is not None for arm in ARMS)
        done, sent = {}, {}
        for arm in ARMS:
            if entry.get(arm) is not None:
                sent[arm] = _send(f"{arm}_arm", "move", pose=_in_base(arm, entry[arm]), arrive=arrive)
        stopped = None
        for arm, goal in sent.items():
            result = await _result(goal)
            record = {"to": [round(float(v), 4) for v in entry[arm][:3]]}
            if "position_error_m" in result:
                record["short_cm"] = round(100 * float(result["position_error_m"]), 1)
                off = math.degrees(float(result.get("orientation_error_rad") or 0.))
                if off > 5:
                    record["off_deg"] = round(off)
            if result.get("ik") not in (None, "exact"):
                record["ik"] = result["ik"]
            done[arm] = record
            reason = result["stop_reason"]
            if reason != "done":
                stopped = stopped or f"{reason}: the {arm} arm's move ended {reason}"
        if grips and not stopped:
            sent = {arm: (_send(f"{arm}_gripper", "grasp") if v <= CLOSED else _send(f"{arm}_gripper", "release", opening=v))
                    for arm, v in grips.items()}
            for arm, goal in sent.items():
                reason = (await _result(goal))["stop_reason"]
                if reason != "reached" and not (grips[arm] <= CLOSED and reason == "stalled"):
                    stopped = stopped or f"{reason}: the {arm} gripper ended {reason}"
                _commanded[arm] = 0. if grips[arm] <= CLOSED else grips[arm]
            done["grip"] = grips
        report["executed"].append(done)
        if stopped:
            report["status"] = "ended" if stopped.startswith("ended:") else f"stopped at pose {index + 1}: {stopped}"
            break
    now = await world.now()
    report["tcp"] = {arm: await _tcp(arm) for arm in ARMS}
    report["grip"] = {}
    for arm in ARMS:
        measured = await _opening(arm)
        command = _commanded.get(arm, 1. if measured > .9 else 0. if measured < .1 else measured)
        holding = None if command > CLOSED else bool(measured > _finger_stop(arm) + HOLDING_MARGIN)
        report["grip"][arm] = {"command": round(command, 2), "measured": round(measured, 3), "holding": holding}
    report["time_s"] = now.time_s
    if now.max_s is not None and now.used_s is not None:
        report["left_s"] = round(max(0., now.max_s - now.used_s), 2)
    return report
