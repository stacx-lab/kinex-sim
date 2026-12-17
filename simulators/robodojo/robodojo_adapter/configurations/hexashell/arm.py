"""X5 arm plan service and move and home actions.

Adapted from HexaShell (Apache 2.0), hexashell/motion/driver.py.
"""
import math

import numpy as np

from kinex_sim.core.actions import Refused

from ..model import Device, Operation
from . import kinematics as H
from .descriptions import HEXA_ARM, HEXA_HOME, HEXA_MOVE, HEXA_PLAN
from .gripper import finger_gap
from .parameters import (
    ALONG_SHARE,
    BLOCK_LAG_M,
    CLOSED,
    DESCENT_M,
    DROP_READING,
    HELD_SHARE,
    HELD_SHIFT_M,
    OPEN_RAISE_LAG_M,
    REACH_M,
    REACH_RAD,
    SETTLE_ACTIONS,
    SETTLE_STILL,
    SETTLE_TOL,
    STOP_LAG_M,
    STOP_MOVED,
    STOP_MOVED_M,
)
from .planner import plan_move, plan_request


def held_way(short, move):
    """Which way an arm that ended short of its command was held, from short (from where it stopped to its
    command) and move (from where it started to its target): up (its command is below where it stopped), down,
    back or sideways; "" when it is not short."""
    short = np.asarray(short, float)
    n = float(np.linalg.norm(short))
    if n < 1e-6:
        return ""
    if -short[2] >= HELD_SHARE * n:
        return "up"
    if short[2] >= HELD_SHARE * n:
        return "down"
    move = np.asarray(move, float)
    m = float(np.linalg.norm(move))
    return "back" if m > 1e-6 and float(short @ move) >= ALONG_SHARE * n * m else "sideways"


class Stall:
    """Watches one arm's grasp point through a plan, step by step: step() says when the arm has stalled against
    something (see STOP_LAG_M)."""

    def __init__(self, chain, command_q, q):
        self.chain = chain
        self.cmd, self.at = chain.grasp_pose(command_q)[:3, 3], chain.grasp_pose(q)[:3, 3]
        self.excess, self.travel, self.lag, self.short = [0.], [], 0., np.zeros(3)

    def step(self, command_q, q):
        cmd, at = self.chain.grasp_pose(command_q)[:3, 3], self.chain.grasp_pose(q)[:3, 3]
        self.short = cmd - at
        self.lag = float(np.linalg.norm(self.short))
        own = float(np.linalg.norm(cmd - self.cmd))
        self.excess.append(self.lag - own)
        self.travel.append((float(np.linalg.norm(at - self.at)), own))
        self.cmd, self.at = cmd, at
        e = self.excess
        if len(e) < 3 or not (e[-1] > STOP_LAG_M and e[-1] > e[-2] > e[-3]):
            return False
        went, asked = (sum(t[i] for t in self.travel[-2:]) for i in (0, 1))
        return went < STOP_MOVED * asked and went < STOP_MOVED_M


def _settle(arms, side, final_q, still=True):
    """Hold the final joint targets until the arm has arrived, or, with still, stands still against
    something: the steps it took."""
    steps = 0
    for i in range(SETTLE_ACTIONS + 4):
        done = float(np.max(np.abs(arms.sim.joints(side) - final_q))) < SETTLE_TOL
        trail = arms.trail[side]
        stuck = still and len(trail) == 3 and float(np.max(np.abs(trail[-1] - trail[0]))) < SETTLE_STILL
        if done or stuck or i >= SETTLE_ACTIONS:
            break
        arms.command[side] = np.asarray(final_q, float).copy()
        yield
        steps += 1
    return steps


def _dropped(arms, side):
    """Whether what a close caught has slipped out: the gripper has closed fully since."""
    if arms.grasped[side] and arms.squeezing(side) and arms.sim.reading(side) <= CLOSED:
        arms.grasped[side] = False
        return True
    return False


def _shifted(arms, side):
    """How far (m) the width the arm holds is off that at the close that caught it, when it has changed by
    more than HELD_SHIFT_M since the last check; else None."""
    was = arms.held_width[side]
    if was is None or not arms.carrying(side):
        return None
    now = finger_gap(arms.sim.reading(side), True)
    if abs(now - was) <= HELD_SHIFT_M:
        return None
    arms.held_width[side] = now
    return None if abs(now - arms.caught_width[side]) <= HELD_SHIFT_M else now - arms.caught_width[side]


def move(arms, side, goal):
    plan = plan_move(arms, side, goal)
    return _run_move(arms, side, plan)


def _run_move(arms, side, plan):
    chain, contact = arms.chains[side], plan["contact"]
    if not plan["reachable"]:
        return {"stop_reason": "unreachable", "reason": plan["reason"], "nearby": plan["nearby"],
                "steps": 0, "raised_m": plan["raised_m"], "curve": plan["curve"]}
    actions, target, pose_start = plan["actions"], plan["target"], plan["start"]
    point = target[:3, 3]
    # a descent with the gripper open and empty: held up at its end, the fingertips rest on something
    open_descent = (not contact and not arms.squeezing(side) and arms.sim.reading(side) >= .3
                    and point[2] <= pose_start[2, 3] - DESCENT_M)
    arms.grip_low[side] = float(arms.sim.reading(side))
    # what it carries slipping out stops the plan, except in the last DESCENT_M of going down and in a move
    # meant to meet resistance
    carry = not contact and arms.carrying(side)
    watch_slip = carry and point[2] >= pose_start[2, 3] - DESCENT_M
    watch_above = plan["final"][2, 3] + DESCENT_M
    stall = None if contact else Stall(chain, arms.command[side], plan["q_start"])
    stop, sent = "", 0
    for q in actions:
        arms.command[side] = np.asarray(q, float).copy()
        yield
        sent += 1
        if sent >= len(actions):
            break  # on the last step there is nothing left to stop: the settle tells
        if carry and arms.sim.reading(side) <= DROP_READING and (
                watch_slip or chain.grasp_pose(q)[2, 3] > watch_above):
            stop = "slip"
        elif stall is not None and stall.step(q, arms.sim.joints(side)):
            stop = "stall"
        elif plan["together"] and arms.halted:
            stop = "partner"
        if stop:
            arms.halted = arms.halted or plan["together"]
            break
    if stop:
        # hold where it is, so that it stops pushing into what holds it
        final_q = np.array(arms.sim.joints(side), float)
        arms.command[side] = final_q.copy()
    else:
        final_q = np.asarray(actions[-1] if actions else plan["q"], float)
    settled = yield from _settle(arms, side, final_q, still=not contact)
    dropped = _dropped(arms, side)
    pose = arms.tcp(side)
    err_m = float(np.linalg.norm(pose[:3, 3] - target[:3, 3]))
    err_r = min(H.angle_between(pose[:3, :3], target[:3, :3]),
                H.angle_between(pose[:3, :3], H.finger_flip(target[:3, :3])) if plan["flipped"] else math.inf)
    # how far behind its command the grasp point ended (when it stalled: when it stopped), and which way
    short = chain.grasp_pose(final_q)[:3, 3] - pose[:3, 3]
    if stop == "stall" and stall.lag > float(np.linalg.norm(short)):
        short = stall.short
    lag = float(np.linalg.norm(short))
    blocked = lag > BLOCK_LAG_M
    way = held_way(short, point - pose_start[:3, 3]) if blocked else ""
    pushing = blocked and arms.pushes_other(side)
    resting = bool(open_descent and way == "up" and not pushing and lag > OPEN_RAISE_LAG_M)
    shifted = None if dropped else _shifted(arms, side)
    reached = err_m <= REACH_M and err_r <= REACH_RAD
    reason = ("dropped" if stop == "slip" or (dropped and watch_slip) else "stalled" if stop == "stall" else
              "partner" if stop == "partner" else "blocked" if blocked else "reached" if reached else "short")
    return {"stop_reason": reason, "steps": sent + settled, "planned": len(actions),
            "sent": sent, "position_error_m": err_m, "orientation_error_rad": err_r, "lag_m": lag, "held": way,
            "path": plan["path"], "flipped": plan["flipped"], "raised_m": plan["raised_m"],
            "near_miss": plan["near_miss"], "curve": plan["curve"], "pushing_other_arm": bool(pushing),
            "fingertips_resting": resting, "dropped": bool(dropped), "holding": bool(arms.carrying(side)),
            "shifted_m": shifted, "contact": contact}


def home(arms, side, goal):
    if goal:
        raise Refused(f"a home goal has no fields, not {sorted(goal)}")
    return _run_home(arms, side)


def _run_home(arms, side):
    """Lift first when below the start height, so the swing home does not drag along the table, then swing
    the joints back to where the episode started."""
    chain, steps, lifted = arms.chains[side], 0, None
    pose = arms.tcp(side)
    start_pose = chain.grasp_pose(arms.start_q[side])
    if pose[2, 3] < start_pose[2, 3] - .02:
        lifted = False
        for lift in (.06, .04, .02):
            goal = pose.copy()
            goal[2, 3] += lift
            q_now = np.array(arms.sim.joints(side), float)
            sol = H.refine(chain, goal, q_now)
            if not (sol.reached and sol.clear):
                continue
            path, _ = H.line_path(chain, q_now, sol.q, goal, H.FAST)
            if path is None:
                continue
            for q in H.actions_for(path, H.FAST):
                arms.command[side] = q.copy()
                yield
                steps += 1
            lifted = True
            break
    q_now = np.array(arms.sim.joints(side), float)
    for q in H.actions_for(H.Path([q_now, arms.start_q[side].copy()], "swing"), H.FAST):
        arms.command[side] = q.copy()
        yield
        steps += 1
    steps += yield from _settle(arms, side, arms.start_q[side])
    dropped = _dropped(arms, side)
    pose = arms.tcp(side)
    err_m = float(np.linalg.norm(pose[:3, 3] - start_pose[:3, 3]))
    err_r = H.angle_between(pose[:3, :3], start_pose[:3, :3])
    reached = err_m <= REACH_M and err_r <= REACH_RAD
    return {"stop_reason": "dropped" if dropped else "reached" if reached else "blocked", "steps": steps,
            "position_error_m": err_m, "orientation_error_rad": err_r, "lifted_first": lifted,
            "dropped": bool(dropped), "holding": bool(arms.carrying(side))}


ARM = Device(HEXA_ARM, targets=False, stop="End the goal and hold the measured posture.", operations=(
    Operation("plan", "service", "custom_interfaces/srv/Json", HEXA_PLAN, plan_request),
    Operation("move", "action", "custom_interfaces/action/Json", HEXA_MOVE, move),
    Operation("home", "action", "custom_interfaces/action/Json", HEXA_HOME, home),
))
