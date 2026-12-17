"""Plan moves and answer plan requests without changing either arm.

Adapted from HexaShell (Apache 2.0), hexashell/motion/driver.py.
"""
import math

import numpy as np

from kinex_sim.core.actions import Refused
from kinex_sim.manipulation import unit_pose

from ..model import SIDES
from . import kinematics as H
from .parameters import (
    CLEAR_RAISE_M,
    FLIP_PITCH,
    MOVE_FIELDS,
    NEAR_ARM_M,
    NEAR_MISS_M,
    NEAR_MISS_RAD,
    REACH_LOWER_M,
    REACH_LOWER_PITCH,
    REACH_M,
    REACH_RAD,
    SWING_DIP_M,
    SWING_OFF_M,
)


def flag(goal, name):
    value = goal.get(name, False)
    if not isinstance(value, bool):
        raise Refused(f"{name} is true or false")
    return value


def _solve(arms, side, target, q_now, flip):
    """The best solution for target, with flip also for it with the fingers half a turn round, as ((rank,
    travel), flipped, goal, solution), and every solution found. Rank 0: reached and clear, 1: a clear near
    miss, 2: neither."""
    options = [(False, target)]
    if flip:
        options.append((True, H.homogeneous(H.finger_flip(target[:3, :3]), target[:3, 3])))
    best, found = None, []
    for flipped, goal in options:
        sol, tried = H.solve(arms.chains[side], goal, q_now, extra_seeds=[arms.start_q[side]])
        found += tried
        near = sol.clear and sol.pos_err <= NEAR_MISS_M and sol.rot_err <= NEAR_MISS_RAD
        rank = (0 if sol.reached and sol.clear else 1 if near else 2, H.travel(q_now, sol.q))
        if best is None or rank < best[0]:
            best = (rank, flipped, goal, sol)
    return best, found


def plan_move(arms, side, goal):
    """The plan of a move goal, without moving: a dict with reachable; when it is, the joint targets of each
    step (actions), the path's kind, the pose it ends at and what was changed to get there; when it is not,
    why and the reachable poses nearby."""
    if set(goal) - set(MOVE_FIELDS) or "pose" not in goal:
        raise Refused(f"a move goal is {{{', '.join(MOVE_FIELDS)}}}, not {sorted(goal)}")
    chain = arms.chains[side]
    path = goal.get("path", "auto")
    if path not in ("auto", "line", "swing"):
        raise Refused("path is auto (a straight line, else a joint swing close to it), line or swing")
    speed = H.GENTLE if flag(goal, "gentle") else H.FAST
    steps = goal.get("steps")
    if steps is not None and (isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 400):
        raise Refused("steps is a whole number from 1 to 400")
    try:
        pose = unit_pose(goal["pose"])
    except Refused:
        raise Refused("pose is [x, y, z, qx, qy, qz, qw] with a unit quaternion") from None
    target = chain.base @ H.matrix(pose)
    q_now = np.array(arms.sim.joints(side), float)
    pose_now = chain.grasp_pose(q_now)
    point = target[:3, 3].copy()
    plan = {"reachable": False, "side": side, "target": target, "start": pose_now, "raised_m": 0.,
            "flipped": False, "near_miss": None, "curve": None, "contact": flag(goal, "contact"),
            "together": flag(goal, "together")}
    if point[2] < chain.table_z + .003:
        return {**plan, "reason": f"the grasp point would be at or below the table top (z {chain.table_z:.3f} "
                                  "in the world)", "nearby": _nearby(arms, side, target, q_now)}
    # an open, empty gripper may also arrive with its fingers half a turn round
    pitch = H.angles_of(target[:3, :3])[0]
    flip = flag(goal, "symmetric") and arms.grip_goal[side] >= .9 and abs(pitch) >= FLIP_PITCH
    (rank, flipped, aim, sol), found = _solve(arms, side, target, q_now, flip)
    stuck = next((s for s in found if s.reached and s.problems), None)
    if stuck is None and sol.problems and sol.pos_err <= NEAR_MISS_M:
        stuck = sol
    if rank[0] == 2 and stuck is not None and stuck.problems == ["fingertips into the table"]:
        # a few mm too low for the fingertips to clear the table: the lowest height that clears it, to the mm
        low = chain.lowest_z(target[:3, :3])
        for mm in range(max(1, math.ceil(1000. * (low - point[2]) - 1e-6) - 1), round(1000 * CLEAR_RAISE_M) + 1):
            higher = target.copy()
            higher[2, 3] = point[2] + mm / 1000.
            best, tried = _solve(arms, side, higher, q_now, flip)
            if best[0][0] < 2:
                plan["raised_m"], target, point = mm / 1000., higher, higher[:3, 3].copy()
                (rank, flipped, aim, sol), found = best, tried
                break
    plan.update(target=target, flipped=flipped)
    if rank[0] == 2:
        stuck = next((s for s in found if s.reached and s.problems), None) or (
            sol if sol.problems and sol.pos_err <= NEAR_MISS_M else None)
        if stuck is not None:
            reason = f"reaching this pose would put the {stuck.problems[0]}"
        else:
            away = float(np.linalg.norm(aim[:3, 3][:2] - chain.base[:3, 3][:2]))
            reason = (f"out of the {side} arm's reach (closest: {100 * sol.pos_err:.0f} cm and "
                      f"{math.degrees(sol.rot_err):.0f} degrees off; the point is {away:.2f} m from the arm's base)")
        return {**plan, "reason": reason, "nearby": _nearby(arms, side, target, q_now)}
    final = chain.grasp_pose(sol.q)
    if rank[0] == 1:
        plan["near_miss"] = {"position_error_m": sol.pos_err, "orientation_error_rad": sol.rot_err}
    found_path, why = None, ""
    if path in ("auto", "line"):
        found_path, why = H.line_path(chain, q_now, sol.q, final, speed)
    if found_path is None and path in ("auto", "swing"):
        swing, swing_why = H.swing_path(chain, q_now, sol.q)
        if swing is None:
            why = f"{why}, and {swing_why}" if why else swing_why
        else:
            off, dip = H.swing_curve(chain, q_now, sol.q)
            plan["curve"] = {"off_m": off, "dip_m": dip}
            if path == "auto" and (off > SWING_OFF_M or dip > SWING_DIP_M):
                return {**plan, "reason": f"{why}, and a joint swing would carry the grasp point up to "
                                          f"{100 * off:.0f} cm off the straight line and {100 * dip:.0f} cm below "
                                          "its lower end: go by a pose between, each leg a straight line, or "
                                          "ask for path swing to take that curve", "nearby": []}
            found_path = swing
    if found_path is None:
        return {**plan, "reason": why + " (try path swing, or a pose between)", "nearby": []}
    actions = H.actions_for(found_path, speed)
    if steps is not None:
        actions = H.stretch(actions, q_now, steps)
    other = SIDES[1 - SIDES.index(side)]
    theirs = arms.chains[other].link_points(arms.sim.joints(other))
    near = min(H.arm_gap(chain.link_points(q), theirs) for q in [*actions[::2], sol.q]) < NEAR_ARM_M
    return {**plan, "reachable": True, "reason": "", "path": found_path.kind, "actions": actions, "q": sol.q,
            "q_start": q_now, "final": final, "near_other_arm": near, "nearby": []}


def arms_meet(arms, plans):
    """Why two plans, run step by step, cannot both run: "" when they can. Arms that start close (two hands
    on one thing) may stay that close, not come closer."""
    left, right = plans["left"], plans["right"]
    points = {side: arms.chains[side].link_points for side in SIDES}
    limit = min(H.arm_gap(points["left"](left["q_start"]), points["right"](right["q_start"])), NEAR_ARM_M)
    for i in range(0, max(len(left["actions"]), len(right["actions"])), 2):
        q = {side: p["actions"][min(i, len(p["actions"]) - 1)] if p["actions"] else p["q_start"]
             for side, p in plans.items()}
        gap = H.arm_gap(points["left"](q["left"]), points["right"](q["right"]))
        if gap < limit - .005:
            return f"the arms would come within {100 * gap:.0f} cm of each other on the way: move them one at a time"
    return ""


def _lands(arms, side, pose, q_now):
    """The solution a move would go to for pose when it lands well within its reach of it, else None."""
    sol, _ = H.solve(arms.chains[side], pose, q_now, extra_seeds=[arms.start_q[side]])
    return sol if sol.clear and sol.pos_err <= .8 * REACH_M and sol.rot_err <= .8 * REACH_RAD else None


def _height(arms, side, target, q_now, offsets):
    """The first height along offsets (from the target's, nearest first) that a move lands on, moved by
    halving to within 3 mm of the nearest such height."""
    point, refused = target[:3, 3], float(target[2, 3])

    def lands(z):
        return _lands(arms, side, H.homogeneous(target[:3, :3], [point[0], point[1], z]), q_now)
    for dz in offsets:
        z = float(point[2]) + dz
        if lands(z) is None:
            refused = z
            continue
        while abs(z - refused) > .003:
            mid = (z + refused) / 2.
            if lands(mid) is None:
                refused = mid
            else:
                z = mid
        return math.floor(z * 1000.) / 1000. if refused > z else math.ceil(z * 1000.) / 1000.
    return None


def _nearby(arms, side, target, q_now):
    """Nearby poses that are reachable, as {change, pose in the arm's base}: the lowest height the fingertips
    clear the table, another height, a flatter pitch, another yaw, the other arm."""
    chain, point = arms.chains[side], target[:3, 3]
    pitch, yaw, roll = H.angles_of(target[:3, :3])
    out = []

    def offer(change, pose, **more):
        out.append({"change": change, "pose": arms.in_base(side, pose), **more})

    def reached(pose):
        sol, _ = H.solve(chain, pose, q_now)
        return sol.reached and sol.clear
    low = chain.lowest_z(target[:3, :3])
    lowest = False
    for z in (low, low + .002, low + .005, low + .01) if point[2] < low else ():
        pose = H.homogeneous(target[:3, :3], [point[0], point[1], z])
        if reached(pose):
            offer("lowest_height", pose)
            lowest = True
            break
    heights = [] if lowest else _heights(arms, side, target, q_now)
    if pitch >= REACH_LOWER_PITCH:
        out += [item for item, last in heights if not last]
        heights = [(item, last) for item, last in heights if last]
    for p in (60., 45., 30., 0.):
        if p < pitch - 5.:
            pose = H.homogeneous(H.rotation_of(p, yaw, roll), point)
            if reached(pose):
                offer("pitch", pose, pitch_deg=p)
                break
    for turn in (90., -90., 45., -45., 180.):
        other_yaw = H.wrap_deg(yaw + turn)
        pose = H.homogeneous(H.rotation_of(pitch, other_yaw, roll), point)
        if reached(pose):
            offer("yaw", pose, yaw_deg=other_yaw)
            break
    out += [item for item, _ in heights]
    other = SIDES[1 - SIDES.index(side)]
    sol, _ = H.solve(arms.chains[other], target, arms.sim.joints(other))
    if sol.reached and sol.clear and not arms.carrying(side):
        out.append({"change": "other_arm", "arm": other, "pose": arms.in_base(other, target)})
    return out


def _heights(arms, side, target, q_now):
    """Other heights at the same place and orientation that a move lands on, as (pose, whether it goes
    last). On the way up, the highest it reaches below the target; otherwise the nearest lower one, else the
    nearest higher one; while holding, both, the lower last."""
    chain, point = arms.chains[side], target[:3, 3]
    holding = arms.carrying(side)
    now_z = float(chain.grasp_pose(q_now)[2, 3])
    rising = point[2] > now_z + .01
    steep = H.angles_of(target[:3, :3])[0] >= REACH_LOWER_PITCH
    floor = max(chain.lowest_z(target[:3, :3]), chain.table_z + .015)
    if rising and (holding or not steep):
        floor = max(floor, now_z + .01)
    down = [-.02, -.04, -.06, -.10] if rising else [-.03, -.06, -.10]
    if steep:
        down += [d for d in (-.15, -.20, -REACH_LOWER_M) if d < down[-1]]

    def item(z):
        pose = H.homogeneous(target[:3, :3], [point[0], point[1], z])
        return {"change": "height", "pose": arms.in_base(side, pose)}
    lower = _height(arms, side, target, q_now, [d for d in down if point[2] + d >= floor])
    if rising:
        return [] if lower is None else [(item(lower), False)]
    out = []
    if lower is not None:
        out.append((item(lower), holding))
        if not holding:
            return out
    higher = _height(arms, side, target, q_now, [.03, .06])
    if higher is not None:
        out.insert(0, (item(higher), False))
    return out


def plan_request(arms, side, request):
    """An arm's plan, as its service replies: what a move goal would do, without moving. With other, the
    other arm's move goal to run in the same steps, also whether the two arms would meet."""
    if not isinstance(request, dict):
        raise Refused("a plan request is a move goal")
    other_goal = request.get("other")
    plan = plan_move(arms, side, {key: value for key, value in request.items() if key != "other"})
    reply = _reply(arms, side, plan)
    if other_goal is not None:
        other = SIDES[1 - SIDES.index(side)]
        theirs = plan_move(arms, other, other_goal)
        reply["other"] = _reply(arms, other, theirs)
        reply["clash"] = (arms_meet(arms, {side: plan, other: theirs})
                          if plan["reachable"] and theirs["reachable"] else "")
    return reply


def _reply(arms, side, plan):
    out = {"reachable": plan["reachable"], "reason": plan["reason"], "raised_m": plan["raised_m"],
           "flipped": plan["flipped"], "near_miss": plan["near_miss"], "curve": plan["curve"],
           "nearby": plan["nearby"]}
    if plan["reachable"]:
        out.update(path=plan["path"], steps=len(plan["actions"]) + 2, pose=arms.in_base(side, plan["final"]),
                   near_other_arm=plan["near_other_arm"])
    return out
