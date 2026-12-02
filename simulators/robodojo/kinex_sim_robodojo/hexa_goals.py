"""The hexashell configuration's goals for the two X5 arms and their grippers: an arm's move and home, a gripper's
grasp and release, and the plan an arm's move would take, asked without moving.

Ported from HexaShell's RoboDojo driver (hexashell/motion/driver.py of https://github.com/HexaFuture/HexaShell,
Apache License 2.0), with its constants, rewritten to advance one control step at a time: each goal is a generator
that yields before every step and returns its result, where HexaShell's loops stepped the simulator themselves.
NumPy only. A goal and its result are the objects of the Json action; poses are [x, y, z, qx, qy, qz, qw] of
<side>_gripper/tcp in <side>_arm/base.

Every step carries joint targets for both arms and an opening for both grippers. An arm that is not moving holds
its last joint target, and each gripper keeps receiving the last opening asked for, so a closed gripper keeps
squeezing what it holds. A gripper's reading is the opening it was last given, which stays within a fifth of its
range of the fingers: fingers stopped on something read wider than closed.
"""
import math

import numpy as np

from . import hexa as H

SIDES = ("left", "right")
# After the last waypoint: at most this many steps until every joint is within SETTLE_TOL (rad); settling ends
# once no joint moved more than SETTLE_STILL over 2 steps: the arm stands against something.
SETTLE_ACTIONS, SETTLE_TOL, SETTLE_STILL = 8, .01, .001
# A move has reached its pose within these.
REACH_M, REACH_RAD = .01, math.radians(5.)
# The grasp point lagging its command by more than this after settling: something blocks it.
BLOCK_LAG_M = .005
# A pose the solver gets this close to is accepted when the exact one is out of reach.
NEAR_MISS_M, NEAR_MISS_RAD = .02, math.radians(8.)
# The other arm counts as pushed when one of its links is this far off its own command with the arms' centre lines
# closer than PUSH_GAP_M, and as right next to an arm when they come within NEAR_ARM_M.
OTHER_PUSH_M, NEAR_ARM_M, PUSH_GAP_M = .005, .08, .20
# An open, empty gripper may arrive with its fingers half a turn round only when asked to point about straight down.
FLIP_PITCH = 85.
# When the straight line fails, an auto path swings the joints only if the grasp point then stays within
# SWING_OFF_M of the line and dips at most SWING_DIP_M below its lower end.
SWING_OFF_M, SWING_DIP_M = .03, .01
# A target at most this much too low for the fingertips to clear the table is raised to the lowest height that
# clears it.
CLEAR_RAISE_M = .005
# A move stops sending the rest of its plan when the arm has stalled: its excess lag (how far the grasp point is
# behind the command, less the command's own last step) is over STOP_LAG_M and has grown for 2 steps, and over
# those 2 steps the grasp point moved less than STOP_MOVED of the command's travel and less than STOP_MOVED_M.
STOP_LAG_M, STOP_MOVED, STOP_MOVED_M = .015, .5, .006
# While a move carries what the arm holds, a reading at or below DROP_READING means it slipped out, and the rest
# is not sent, except in the last DESCENT_M of going down, where touching down can look like a slip.
DROP_READING, DESCENT_M = .005, .02
# Which way a blocked arm was held: the part of the move it did not make pointing up or down by at least HELD_SHARE
# of its length is held down or held up; along the move by at least ALONG_SHARE, held back; else pushed sideways.
HELD_SHARE, ALONG_SHARE = .5, .7
# A descent with the gripper open and empty that ends held up by more than this has its fingertips resting on
# something: a close there pinches an edge.
OPEN_RAISE_LAG_M = .010
# What an arm holds has shifted in the fingers when the width it holds is more than this off that at the close.
HELD_SHIFT_M = .003
# Pointing at least this steeply down, nearby poses also try heights down to REACH_LOWER_M below the asked one.
REACH_LOWER_PITCH, REACH_LOWER_M = 80., .25
# A gripper: at most this many steps for one opening change. A squeezing gripper reading at most CLOSED has closed
# fully, nothing between the pads; one reading at least JAMMED has hardly closed, the fingers blocked.
GRIP_ACTIONS, CLOSED, JAMMED = 12, .01, .78
# The gap between the pads (m) for a reading: while squeezing GAP0 + GAP_PER_UNIT * reading, else
# FREE_GAP_AT_ZERO + FREE_GAP_PER_UNIT * reading; fully open, OPEN_GAP_M.
GAP0, GAP_PER_UNIT, FREE_GAP_AT_ZERO, FREE_GAP_PER_UNIT, OPEN_GAP_M = .0023, .1091, -.0193, .108, .089
# An open while the arm holds something that stops more than RELEASE_SHORT short of its opening, with the fingers
# less than FREE_GAP_M wider than the width held, may still be on what it held.
FREE_GAP_M, RELEASE_SHORT = .02, .15
MOVE_FIELDS = ("pose", "path", "gentle", "contact", "symmetric", "steps", "together", "other")


class Refused(ValueError):
    """A goal that is none: it ends as it starts, commanding nothing."""


def finger_gap(reading, squeezing):
    """Metres between the finger pads for a gripper reading (an estimate)."""
    if squeezing:
        return max(0., GAP0 + GAP_PER_UNIT * reading)
    return max(0., FREE_GAP_AT_ZERO + FREE_GAP_PER_UNIT * reading)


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


def grip_still(history, goal):
    if len(history) >= 2 and abs(history[-1] - goal) < .01 and abs(history[-2] - goal) < .01:
        return True
    return len(history) >= 3 and abs(history[-1] - history[-2]) < .004 and abs(history[-2] - history[-3]) < .004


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


def number(goal, name, low, high, default):
    value = goal.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
            or not low <= value <= high:
        raise Refused(f"{name} is a number from {low:g} to {high:g}")
    return float(value)


def flag(goal, name):
    value = goal.get(name, False)
    if not isinstance(value, bool):
        raise Refused(f"{name} is true or false")
    return value


def pose_of(value, name="pose"):
    try:
        pose = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        pose = None
    if pose is None or pose.shape != (7,) or not np.all(np.isfinite(pose)) or np.linalg.norm(pose[3:]) < 1e-6:
        raise Refused(f"{name} is [x, y, z, qx, qy, qz, qw] with a unit quaternion")
    return np.r_[pose[:3], pose[3:] / np.linalg.norm(pose[3:])]


class Arms:
    """The goals of one episode's arms and grippers, as SimulatorBackend's actions and services report them:
    start and end between steps, commands() before a step and stepped() after it, call() for a plan.

    sim is the backend, which gives joints(side), the arm's measured joints, and reading(side), its gripper's
    reading. chains maps each side to its ArmChain."""

    OPERATIONS = tuple(f"{side}_{device}/{name}" for side in SIDES for device, name in (
        ("arm", "move"), ("arm", "home"), ("gripper", "grasp"), ("gripper", "release")))
    SERVICES = tuple(f"{side}_arm/plan" for side in SIDES)

    def __init__(self, sim, chains):
        self.sim, self.chains = sim, chains
        self.goals, self.active = {}, {}  # operation -> its report; operation -> the generator of one that runs
        self.start_q = {side: np.array(sim.joints(side), float) for side in SIDES}
        self.command = {side: q.copy() for side, q in self.start_q.items()}
        self.grip_goal = {side: float(np.clip(sim.reading(side), 0., 1.)) for side in SIDES}
        # per arm: whether it holds what a close caught, the lowest reading since its last motion began, the
        # width it holds when the close caught it and as the last check for a shift saw it, its joints after each
        # of the last 3 steps, and the plan of a move that runs with the other arm's
        self.grasped = dict.fromkeys(SIDES, False)
        self.grip_low = {side: float(sim.reading(side)) for side in SIDES}
        self.caught_width, self.held_width = dict.fromkeys(SIDES), dict.fromkeys(SIDES)
        self.trail = {side: [q.copy()] for side, q in self.start_q.items()}
        self.halted = False  # a move that runs together with the other arm's stopped early: the other stops too

    # -- readings --------------------------------------------------------------------------------------------
    def tcp(self, side):
        """The measured grasp point in the world, a 4x4 pose."""
        return self.chains[side].grasp_pose(self.sim.joints(side))

    def in_base(self, side, pose):
        """A world pose as [x, y, z, qx, qy, qz, qw] in the arm's base."""
        return [float(v) for v in H.seven(np.linalg.inv(self.chains[side].base) @ pose)]

    def squeezing(self, side):
        return self.grip_goal[side] <= .05

    def holding(self, side):
        """True: closed on something; False: open, or closed fully; None: the fingers did not close."""
        if not self.squeezing(side):
            return False
        reading = self.sim.reading(side)
        return None if reading >= JAMMED else reading > CLOSED

    def carrying(self, side):
        """It holds what a close caught, and has neither let go of it nor dropped it since."""
        return self.grasped[side] and self.holding(side) is True

    def other_offset(self, side):
        """How far the other arm's links are off its own command, and how close the arms' centre lines are (m)."""
        other = SIDES[1 - SIDES.index(side)]
        theirs = self.chains[other].link_points(self.sim.joints(other))
        gap = H.arm_gap(self.chains[side].link_points(self.sim.joints(side)), theirs)
        pushed = float(np.max(np.linalg.norm(theirs - self.chains[other].link_points(self.command[other]), axis=1)))
        return pushed, gap

    def pushes_other(self, side):
        pushed, gap = self.other_offset(side)
        return pushed > OTHER_PUSH_M and gap < PUSH_GAP_M

    # -- planning --------------------------------------------------------------------------------------------
    def _solve(self, side, target, q_now, flip):
        """The best solution for target, with flip also for it with the fingers half a turn round, as ((rank,
        travel), flipped, goal, solution), and every solution found. Rank 0: reached and clear, 1: a clear near
        miss, 2: neither."""
        options = [(False, target)]
        if flip:
            options.append((True, H.homogeneous(H.finger_flip(target[:3, :3]), target[:3, 3])))
        best, found = None, []
        for flipped, goal in options:
            sol, tried = H.solve(self.chains[side], goal, q_now, extra_seeds=[self.start_q[side]])
            found += tried
            near = sol.clear and sol.pos_err <= NEAR_MISS_M and sol.rot_err <= NEAR_MISS_RAD
            rank = (0 if sol.reached and sol.clear else 1 if near else 2, H.travel(q_now, sol.q))
            if best is None or rank < best[0]:
                best = (rank, flipped, goal, sol)
        return best, found

    def plan(self, side, goal):
        """The plan of a move goal, without moving: a dict with reachable; when it is, the joint targets of each
        step (actions), the path's kind, the pose it ends at and what was changed to get there; when it is not,
        why and the reachable poses nearby."""
        if set(goal) - set(MOVE_FIELDS) or "pose" not in goal:
            raise Refused(f"a move goal is {{{', '.join(MOVE_FIELDS)}}}, not {sorted(goal)}")
        chain = self.chains[side]
        path = goal.get("path", "auto")
        if path not in ("auto", "line", "swing"):
            raise Refused("path is auto (a straight line, else a joint swing close to it), line or swing")
        speed = H.GENTLE if flag(goal, "gentle") else H.FAST
        steps = goal.get("steps")
        if steps is not None and (isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 400):
            raise Refused("steps is a whole number from 1 to 400")
        target = chain.base @ H.matrix(pose_of(goal["pose"]))
        q_now = np.array(self.sim.joints(side), float)
        pose_now = chain.grasp_pose(q_now)
        point = target[:3, 3].copy()
        plan = {"reachable": False, "side": side, "target": target, "start": pose_now, "raised_m": 0.,
                "flipped": False, "near_miss": None, "curve": None, "contact": flag(goal, "contact"),
                "together": flag(goal, "together")}
        if point[2] < chain.table_z + .003:
            return {**plan, "reason": f"the grasp point would be at or below the table top (z {chain.table_z:.3f} "
                                      "in the world)", "nearby": self._nearby(side, target, q_now)}
        # an open, empty gripper may also arrive with its fingers half a turn round
        pitch = H.angles_of(target[:3, :3])[0]
        flip = flag(goal, "symmetric") and self.grip_goal[side] >= .9 and abs(pitch) >= FLIP_PITCH
        (rank, flipped, aim, sol), found = self._solve(side, target, q_now, flip)
        stuck = next((s for s in found if s.reached and s.problems), None)
        if stuck is None and sol.problems and sol.pos_err <= NEAR_MISS_M:
            stuck = sol
        if rank[0] == 2 and stuck is not None and stuck.problems == ["fingertips into the table"]:
            # a few mm too low for the fingertips to clear the table: the lowest height that clears it, to the mm
            low = chain.lowest_z(target[:3, :3])
            for mm in range(max(1, math.ceil(1000. * (low - point[2]) - 1e-6) - 1), round(1000 * CLEAR_RAISE_M) + 1):
                higher = target.copy()
                higher[2, 3] = point[2] + mm / 1000.
                best, tried = self._solve(side, higher, q_now, flip)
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
            return {**plan, "reason": reason, "nearby": self._nearby(side, target, q_now)}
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
        theirs = self.chains[other].link_points(self.sim.joints(other))
        near = min(H.arm_gap(chain.link_points(q), theirs) for q in [*actions[::2], sol.q]) < NEAR_ARM_M
        return {**plan, "reachable": True, "reason": "", "path": found_path.kind, "actions": actions, "q": sol.q,
                "q_start": q_now, "final": final, "near_other_arm": near, "nearby": []}

    def arms_meet(self, plans):
        """Why two plans, run step by step, cannot both run: "" when they can. Arms that start close (two hands
        on one thing) may stay that close, not come closer."""
        left, right = plans["left"], plans["right"]
        points = {side: self.chains[side].link_points for side in SIDES}
        limit = min(H.arm_gap(points["left"](left["q_start"]), points["right"](right["q_start"])), NEAR_ARM_M)
        for i in range(0, max(len(left["actions"]), len(right["actions"])), 2):
            q = {side: p["actions"][min(i, len(p["actions"]) - 1)] if p["actions"] else p["q_start"]
                 for side, p in plans.items()}
            gap = H.arm_gap(points["left"](q["left"]), points["right"](q["right"]))
            if gap < limit - .005:
                return f"the arms would come within {100 * gap:.0f} cm of each other on the way: move them one at a time"
        return ""

    def _lands(self, side, pose, q_now):
        """The solution a move would go to for pose when it lands well within its reach of it, else None."""
        sol, _ = H.solve(self.chains[side], pose, q_now, extra_seeds=[self.start_q[side]])
        return sol if sol.clear and sol.pos_err <= .8 * REACH_M and sol.rot_err <= .8 * REACH_RAD else None

    def _height(self, side, target, q_now, offsets):
        """The first height along offsets (from the target's, nearest first) that a move lands on, moved by
        halving to within 3 mm of the nearest such height."""
        point, refused = target[:3, 3], float(target[2, 3])

        def lands(z):
            return self._lands(side, H.homogeneous(target[:3, :3], [point[0], point[1], z]), q_now)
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

    def _nearby(self, side, target, q_now):
        """Nearby poses that are reachable, as {change, pose in the arm's base}: the lowest height the fingertips
        clear the table, another height, a flatter pitch, another yaw, the other arm."""
        chain, point = self.chains[side], target[:3, 3]
        pitch, yaw, roll = H.angles_of(target[:3, :3])
        out = []

        def offer(change, pose, **more):
            out.append({"change": change, "pose": self.in_base(side, pose), **more})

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
        heights = [] if lowest else self._heights(side, target, q_now)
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
        sol, _ = H.solve(self.chains[other], target, self.sim.joints(other))
        if sol.reached and sol.clear and not self.carrying(side):
            out.append({"change": "other_arm", "arm": other, "pose": self.in_base(other, target)})
        return out

    def _heights(self, side, target, q_now):
        """Other heights at the same place and orientation that a move lands on, as (pose, whether it goes
        last). On the way up, the highest it reaches below the target; otherwise the nearest lower one, else the
        nearest higher one; while holding, both, the lower last."""
        chain, point = self.chains[side], target[:3, 3]
        holding = self.carrying(side)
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
            return {"change": "height", "pose": self.in_base(side, pose)}
        lower = self._height(side, target, q_now, [d for d in down if point[2] + d >= floor])
        if rising:
            return [] if lower is None else [(item(lower), False)]
        out = []
        if lower is not None:
            out.append((item(lower), holding))
            if not holding:
                return out
        higher = self._height(side, target, q_now, [.03, .06])
        if higher is not None:
            out.insert(0, (item(higher), False))
        return out

    def call(self, operation, request):
        """An arm's plan, as its service replies: what a move goal would do, without moving. With other, the
        other arm's move goal to run in the same steps, also whether the two arms would meet."""
        side = operation.partition("_")[0]
        if not isinstance(request, dict):
            raise Refused("a plan request is a move goal")
        other_goal = request.get("other")
        plan = self.plan(side, {key: value for key, value in request.items() if key != "other"})
        reply = self._reply(side, plan)
        if other_goal is not None:
            other = SIDES[1 - SIDES.index(side)]
            theirs = self.plan(other, other_goal)
            reply["other"] = self._reply(other, theirs)
            reply["clash"] = (self.arms_meet({side: plan, other: theirs})
                              if plan["reachable"] and theirs["reachable"] else "")
        return reply

    def _reply(self, side, plan):
        out = {"reachable": plan["reachable"], "reason": plan["reason"], "raised_m": plan["raised_m"],
               "flipped": plan["flipped"], "near_miss": plan["near_miss"], "curve": plan["curve"],
               "nearby": plan["nearby"]}
        if plan["reachable"]:
            out.update(path=plan["path"], steps=len(plan["actions"]) + 2, pose=self.in_base(side, plan["final"]),
                       near_other_arm=plan["near_other_arm"])
        return out

    # -- lifecycle -------------------------------------------------------------------------------------------
    def commands(self):
        """What every group is commanded for the next step: each arm's joint targets and each gripper's opening."""
        out = {}
        for side in SIDES:
            out[f"{side}_arm"], out[f"{side}_gripper"] = self.command[side], [self.grip_goal[side]]
        return out

    def start(self, operation, goal):
        device, name = operation.split("/")
        side = device.partition("_")[0]
        self.active.pop(operation, None)
        try:
            if not isinstance(goal, dict):
                raise Refused("a goal is a JSON object")
            routine = getattr(self, f"_{name}")(side, goal)
        except Refused as error:  # it commands nothing: the device goes on as it was
            self.goals[operation] = {"status": "aborted", "feedback": None, "commands": {},
                                     "result": {"stop_reason": "invalid", "message": str(error)}}
            return
        self.active[operation] = routine
        self._advance(operation)

    def end(self, operation, reason):
        if self.active.pop(operation, None) is not None:
            side = operation.partition("_")[0]
            if operation.split("/")[1] in ("move", "home"):
                self.command[side] = np.array(self.sim.joints(side), float)  # hold where it is
            self._finish(operation, {"stop_reason": "ended"}, reason)

    def _group(self, operation):
        return operation.split("/")[0]

    def _held(self, operation):
        side, group = operation.partition("_")[0], self._group(operation)
        return self.command[side] if group.endswith("_arm") else [self.grip_goal[side]]

    def _advance(self, operation):
        try:
            next(self.active[operation])
        except StopIteration as stop:
            del self.active[operation]
            self._finish(operation, stop.value)
            return
        side, group = operation.partition("_")[0], self._group(operation)
        feedback = ({"pose": self.in_base(side, self.tcp(side))} if group.endswith("_arm")
                    else {"reading": float(self.sim.reading(side))})
        self.goals[operation] = {"status": None, "result": None, "feedback": feedback,
                                 "commands": {group: self._held(operation)}}

    def _finish(self, operation, result, text=None):
        side, group = operation.partition("_")[0], self._group(operation)
        result = dict(result)
        reason = result["stop_reason"]
        done = reason == "reached" or (reason == "blocked" and result.get("contact"))
        if group.endswith("_arm") and reason != "unreachable":
            result["pose"] = self.in_base(side, self.tcp(side))
        result["message"] = text or self._words(operation, result)
        self.goals[operation] = {"status": "succeeded" if done else "aborted", "feedback": None,
                                 "commands": {group: self._held(operation)}, "result": result}

    @staticmethod
    def _words(operation, result):
        reason = result["stop_reason"].replace("_", " ")
        if reason == "unreachable":
            return f"unreachable: {result['reason']}"
        steps = f" after {result.get('steps', 0)} steps"
        if operation.endswith("/move"):
            return (f"{reason}: {result['position_error_m']:.3f} m and {result['orientation_error_rad']:.3f} rad from "
                    f"the pose, {result['lag_m']:.3f} m behind its command{steps}")
        if operation.endswith("/home"):
            return f"{reason}: {result['position_error_m']:.3f} m from the start pose{steps}"
        return f"{reason}: reading {result['reading']:.3f}, the pads {result['width_m']:.4f} m apart{steps}"

    def stepped(self):
        """After a step: note what every arm did, then advance every goal."""
        for side in SIDES:
            self.grip_low[side] = min(self.grip_low[side], float(self.sim.reading(side)))
            self.trail[side] = [*self.trail[side][-2:], np.array(self.sim.joints(side), float)]
        for operation in list(self.active):
            self._advance(operation)
        if not any(operation.endswith("/move") for operation in self.active):
            self.halted = False

    # -- an arm's goals: generators that yield before each step and return their result -----------------------------
    def _settle(self, side, final_q, still=True):
        """Hold the final joint targets until the arm has arrived, or, with still, stands still against
        something: the steps it took."""
        steps = 0
        for i in range(SETTLE_ACTIONS + 4):
            done = float(np.max(np.abs(self.sim.joints(side) - final_q))) < SETTLE_TOL
            trail = self.trail[side]
            stuck = still and len(trail) == 3 and float(np.max(np.abs(trail[-1] - trail[0]))) < SETTLE_STILL
            if done or stuck or i >= SETTLE_ACTIONS:
                break
            self.command[side] = np.asarray(final_q, float).copy()
            yield
            steps += 1
        return steps

    def _dropped(self, side):
        """Whether what a close caught has slipped out: the gripper has closed fully since."""
        if self.grasped[side] and self.squeezing(side) and self.sim.reading(side) <= CLOSED:
            self.grasped[side] = False
            return True
        return False

    def _shifted(self, side):
        """How far (m) the width the arm holds is off that at the close that caught it, when it has changed by
        more than HELD_SHIFT_M since the last check; else None."""
        was = self.held_width[side]
        if was is None or not self.carrying(side):
            return None
        now = finger_gap(self.sim.reading(side), True)
        if abs(now - was) <= HELD_SHIFT_M:
            return None
        self.held_width[side] = now
        return None if abs(now - self.caught_width[side]) <= HELD_SHIFT_M else now - self.caught_width[side]

    def _move(self, side, goal):
        plan = self.plan(side, goal)
        return self._run_move(side, plan)

    def _run_move(self, side, plan):
        chain, contact = self.chains[side], plan["contact"]
        if not plan["reachable"]:
            return {"stop_reason": "unreachable", "reason": plan["reason"], "nearby": plan["nearby"],
                    "steps": 0, "raised_m": plan["raised_m"], "curve": plan["curve"]}
            yield  # (a generator: an unreachable pose ends as it starts, and nothing moves)
        actions, target, pose_start = plan["actions"], plan["target"], plan["start"]
        point = target[:3, 3]
        # a descent with the gripper open and empty: held up at its end, the fingertips rest on something
        open_descent = (not contact and not self.squeezing(side) and self.sim.reading(side) >= .3
                        and point[2] <= pose_start[2, 3] - DESCENT_M)
        self.grip_low[side] = float(self.sim.reading(side))
        # what it carries slipping out stops the plan, except in the last DESCENT_M of going down and in a move
        # meant to meet resistance
        carry = not contact and self.carrying(side)
        watch_slip = carry and point[2] >= pose_start[2, 3] - DESCENT_M
        watch_above = plan["final"][2, 3] + DESCENT_M
        stall = None if contact else Stall(chain, self.command[side], plan["q_start"])
        stop, sent = "", 0
        for q in actions:
            self.command[side] = np.asarray(q, float).copy()
            yield
            sent += 1
            if sent >= len(actions):
                break  # on the last step there is nothing left to stop: the settle tells
            if carry and self.sim.reading(side) <= DROP_READING and (
                    watch_slip or chain.grasp_pose(q)[2, 3] > watch_above):
                stop = "slip"
            elif stall is not None and stall.step(q, self.sim.joints(side)):
                stop = "stall"
            elif plan["together"] and self.halted:
                stop = "partner"
            if stop:
                self.halted = self.halted or plan["together"]
                break
        if stop:
            # hold where it is, so that it stops pushing into what holds it
            final_q = np.array(self.sim.joints(side), float)
            self.command[side] = final_q.copy()
        else:
            final_q = np.asarray(actions[-1] if actions else plan["q"], float)
        settled = yield from self._settle(side, final_q, still=not contact)
        dropped = self._dropped(side)
        pose = self.tcp(side)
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
        pushing = blocked and self.pushes_other(side)
        resting = bool(open_descent and way == "up" and not pushing and lag > OPEN_RAISE_LAG_M)
        shifted = None if dropped else self._shifted(side)
        reached = err_m <= REACH_M and err_r <= REACH_RAD
        reason = ("dropped" if stop == "slip" or (dropped and watch_slip) else "stalled" if stop == "stall" else
                  "partner" if stop == "partner" else "blocked" if blocked else "reached" if reached else "short")
        return {"stop_reason": reason, "steps": sent + settled, "planned": len(actions),
                "sent": sent, "position_error_m": err_m, "orientation_error_rad": err_r, "lag_m": lag, "held": way,
                "path": plan["path"], "flipped": plan["flipped"], "raised_m": plan["raised_m"],
                "near_miss": plan["near_miss"], "curve": plan["curve"], "pushing_other_arm": bool(pushing),
                "fingertips_resting": resting, "dropped": bool(dropped), "holding": bool(self.carrying(side)),
                "shifted_m": shifted, "contact": contact}

    def _home(self, side, goal):
        if goal:
            raise Refused(f"a home goal has no fields, not {sorted(goal)}")
        return self._run_home(side)

    def _run_home(self, side):
        """Lift first when below the start height, so the swing home does not drag along the table, then swing
        the joints back to where the episode started."""
        chain, steps, lifted = self.chains[side], 0, None
        pose = self.tcp(side)
        start_pose = chain.grasp_pose(self.start_q[side])
        if pose[2, 3] < start_pose[2, 3] - .02:
            lifted = False
            for lift in (.06, .04, .02):
                goal = pose.copy()
                goal[2, 3] += lift
                q_now = np.array(self.sim.joints(side), float)
                sol = H.refine(chain, goal, q_now)
                if not (sol.reached and sol.clear):
                    continue
                path, _ = H.line_path(chain, q_now, sol.q, goal, H.FAST)
                if path is None:
                    continue
                for q in H.actions_for(path, H.FAST):
                    self.command[side] = q.copy()
                    yield
                    steps += 1
                lifted = True
                break
        q_now = np.array(self.sim.joints(side), float)
        for q in H.actions_for(H.Path([q_now, self.start_q[side].copy()], "swing"), H.FAST):
            self.command[side] = q.copy()
            yield
            steps += 1
        steps += yield from self._settle(side, self.start_q[side])
        dropped = self._dropped(side)
        pose = self.tcp(side)
        err_m = float(np.linalg.norm(pose[:3, 3] - start_pose[:3, 3]))
        err_r = H.angle_between(pose[:3, :3], start_pose[:3, :3])
        reached = err_m <= REACH_M and err_r <= REACH_RAD
        return {"stop_reason": "dropped" if dropped else "reached" if reached else "blocked", "steps": steps,
                "position_error_m": err_m, "orientation_error_rad": err_r, "lifted_first": lifted,
                "dropped": bool(dropped), "holding": bool(self.carrying(side))}

    # -- a gripper's goals -----------------------------------------------------------------------------------
    def _grasp(self, side, goal):
        if goal:
            raise Refused(f"a grasp goal has no fields, not {sorted(goal)}")
        return self._grip(side, 0.)

    def _release(self, side, goal):
        if set(goal) - {"opening"}:
            raise Refused(f"a release goal is {{opening}}, not {sorted(goal)}")
        return self._grip(side, number(goal, "opening", 0., 1., 1.))

    def _grip(self, side, goal):
        """Send the gripper an opening and wait until its reading stops changing: what it then holds, by its
        reading."""
        before = float(self.sim.reading(side))
        was_squeezing = self.squeezing(side)
        released = self.held_width[side] if goal > .05 and self.carrying(side) else None
        self.grip_goal[side] = goal
        history, steps = [before], 0
        while steps < GRIP_ACTIONS:
            yield
            steps += 1
            history.append(float(self.sim.reading(side)))
            if steps >= 2 and grip_still(history, goal):
                break
        if goal > before + .05:  # opening: the reading leads the fingers; let them arrive
            for _ in range(2):
                yield
                steps += 1
        reading = float(self.sim.reading(side))
        squeezing = goal <= .05
        holding = self.holding(side) if squeezing else False
        if not squeezing or holding is not True:
            self.grasped[side] = False
            self.caught_width[side] = self.held_width[side] = None
        elif not was_squeezing:
            self.grasped[side] = True  # a new close that stopped on something
            self.caught_width[side] = self.held_width[side] = finger_gap(reading, True)
        short = goal > .05 and reading < goal - .05
        caught = bool(short and released is not None and reading < goal - RELEASE_SHORT
                      and finger_gap(reading, False) < released + FREE_GAP_M)
        between = bool(.05 < goal < .95 and reading > goal + .05)
        return {"stop_reason": "caught" if caught else "reached", "steps": steps, "reading": reading,
                "width_m": finger_gap(reading, squeezing), "holding": holding is True,
                "fingers_blocked": holding is None, "opened_short": bool(short), "something_between": between}
