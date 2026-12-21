"""The goal configuration's goals: the tool-point mover of the Programmable System 1 study (kinex-sys1's
programvla.kinex.executor) as the arms' own move, and grippers that run until their fingers stop.

A move goal is a pose of the gripper's TCP. The arm solves it once for its joints, by inverse kinematics on its model
from the joints it has, its usual posture and its home, preferring a posture within the joint ranges it usually works
in; where the pose's orientation cannot be taken it turns the hand about its approach axis (free roll) or keeps the
position alone, and the result says so. It then runs its joints to the solution together, on the rest-to-rest quintic
of Kinex's lib.motion.trajectory, one point per control step, and settles. Nothing ends the path early, contact
included. When the settling ends, the joints no longer gaining on the solution or out of time, with a joint still
outside the pass-through tolerance, the move ends blocked: it aborts and the arm holds its measured joints, unless the
goal declared contact (a press, or an approach meant to meet an object or the table); then it succeeds and the arm
holds the solution. The result says how far the TCP ended from the pose. No ROS and no SAPIEN: a goal, its feedback
and its result are the objects of the Json action; joints are radians and poses [x, y, z, qx, qy, qz, qw] in the arm's
base.
"""
import math

import numpy as np

from kinex_sim import manipulation as goals
from kinex_sim.core.actions import Refused

# The TCP, <gripper>/tcp, which move goals control: upstream's gripper centre (Robot.get_<side>_tcp_pose), the ALOHA
# AgileX embodiment's gripper_bias ahead of the flange along its x, turned as the flange is.
TCP = np.array([.12, 0., 0.])
# Joint-space timing, Kinex's kinex.common.timing.rest_to_rest_s: the quintic lasts what the joint that travels
# farthest needs within VELOCITY and ACCELERATION: the acceleration bound of upstream's expert planner for this
# embodiment (cuRobo's cspace max_acceleration), the pace of its demonstrations, under a 3 rad/s cap (a 1 rad reach
# lasts 1.39 s).
VELOCITY, ACCELERATION = 3., 3.
# After the last point the arm settles, SETTLE_STEPS steps at a time and at most SETTLE_TRIES times, until its joints are
# within ARRIVED_RAD of the solution (PASSING_RAD for a pose it passes through) or gain less than GAIN_RAD.
SETTLE_STEPS, SETTLE_TRIES, ARRIVED_RAD, PASSING_RAD, GAIN_RAD = 2, 5, .005, .03, .002
# A solution must put the TCP within REACH_M of the pose's position. The kinds of solve, tried in turn.
REACH_M = .015
KINDS = ("exact", "free roll", "position")
# The joint ranges each arm usually works in (rad, joint1..joint6): those of upstream's RoboTwin 2.0 Clean expert
# demonstrations, as the released VLAct OFT Clean checkpoint's dataset statistics tabulate them (their min, max and
# mean). The arm URDFs' limits are placeholders (+/-10 rad), so an IK solution can be a posture the arm cannot take,
# the elbow folded the other way. A solution with a joint more than RANGE_MARGIN outside its range is unusual, on a joint
# whose range spans less than a turn.
USUAL = {
    "left": {"min": (-7.3408, -0.0003, -0.1191, -1.9268, -1.4217, -6.2323),
             "max": (5.6815, 3.888, 4.5009, 1.7898, 1.5633, 4.3897),
             "mean": (-0.219, 1.0505, 0.7662, -0.3331, 0.0637, -0.0698)},
    "right": {"min": (-6.3173, -0.5743, -0.0053, -1.9894, -2.1286, -6.2695),
              "max": (1.3893, 3.2426, 3.6589, 1.9531, 1.3971, 3.5038),
              "mean": (0.2312, 1.1413, 0.852, -0.3788, -0.0255, 0.0403)},
}
RANGE_MARGIN = .15
FIELDS = ("pose", "arrive", "contact")
# A gripper's goal has GRIP_STEPS steps for fingers that neither arrive nor stall: the mover waited up to 1.2 s.
GRIP_STEPS = 30


def tcp(pose):
    """The TCP pose of a flange pose."""
    return goals.tcp(pose, TCP)


def flange(pose):
    """The flange pose of a TCP pose."""
    return goals.flange(pose, TCP)


def rest_to_rest_s(distance, velocity=VELOCITY, acceleration=ACCELERATION):
    """Seconds of a rest-to-rest quintic over distance within a velocity and an acceleration bound."""
    distance = abs(float(distance))
    return max(1.875 * distance / velocity, math.sqrt(10 / math.sqrt(3) * distance / acceleration))


def quintic(start, goal, period):
    """The joint points of a rest-to-rest quintic from start to goal, one per control step of period seconds."""
    start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    travel = float(np.abs(goal - start).max()) if len(goal) else 0.
    count = max(1, math.ceil(rest_to_rest_s(travel) / period - 1e-9))
    return [start + (goal - start) * t ** 3 * (10 + t * (-15 + 6 * t)) for t in (np.arange(1, count + 1) / count)]


def usual(joints, side):
    """Whether arm joints lie within the side's usual ranges (a joint whose range spans a turn is not limited)."""
    low, high = np.asarray(USUAL[side]["min"]), np.asarray(USUAL[side]["max"])
    limited = high - low < 2 * np.pi
    joints = np.asarray(joints, dtype=float)
    return bool(np.all(~limited | ((joints >= low - RANGE_MARGIN) & (joints <= high + RANGE_MARGIN))))


def choose(solve, measured, home, side):
    """The mover's solve: for each kind in turn, from the measured joints and, when that gives no usual posture, from
    the usual posture's mean and from home; the first kind with a usual solution wins, its one nearest the measured
    joints; with none usual, the first solution found. solve(kind, start) -> joints or None. Returns (joints, kind,
    start) or (None, None, None)."""
    measured = np.asarray(measured, dtype=float)
    starts = (("measured", measured), ("usual posture", np.asarray(USUAL[side]["mean"], dtype=float)),
              ("home", np.asarray(home, dtype=float)))
    fallback = None
    for kind in KINDS:
        inside = []
        for label, start in starts:
            joints = solve(kind, start)
            if joints is None:
                continue
            if usual(joints, side):
                inside.append((float(np.abs(joints - measured).max()), label, joints))
                if label == "measured":
                    break  # the solution nearest the arm's posture is usual: no other start is needed
            elif fallback is None:
                fallback = (joints, kind, label)
        if inside:
            _, label, joints = min(inside, key=lambda item: item[0])
            return joints, kind, label
    return fallback if fallback is not None else (None, None, None)


def parse(goal):
    """A move goal's (pose, arrive, contact), the action's object {pose, arrive, contact}; Refused says why it is
    none."""
    if not isinstance(goal, dict) or set(goal) - set(FIELDS) or "pose" not in goal:
        raise Refused(f"a move goal is {{{', '.join(FIELDS)}}}, not {sorted(goal) if isinstance(goal, dict) else goal!r}")
    arrive = goal.get("arrive", True)
    if not isinstance(arrive, bool):
        raise Refused("arrive is true or false")
    contact = goal.get("contact", False)
    if not isinstance(contact, bool):
        raise Refused("contact is true or false")
    return goals.unit_pose(goal["pose"], "goal pose"), arrive, contact


class JointMove:
    """A move in joint space: commands the points of its path one step at a time, then the solution while the arm
    settles. It aborts if the joints stop gaining on the solution or run out of settling time while still outside
    the tolerance for passing through, unless the goal declared contact (a press, or an approach meant to meet an
    object): its blocked then succeeds, as HexaShell's contact moves do. TCP errors describe the result, including
    any relaxation by the solver."""

    def __init__(self, pose, arrive, path, kind, start, contact=False):
        self.pose, self.arrive, self.path, self.kind, self.start = np.asarray(pose, dtype=float), arrive, path, kind, start
        self.contact = contact
        self.goal = np.asarray(path[-1], dtype=float)
        self.steps, self.index, self.tries, self.lag, self.waited = -1, 0, 0, None, 0
        self.command = self.path[0]
        self.tcp = None

    def observe(self, joints, tcp):
        """Take the arm's joints and TCP pose measured after a step, or before the first: why the goal ends, or None
        while it goes on."""
        self.tcp, self.steps = np.asarray(tcp, dtype=float), self.steps + 1
        if not self.steps:
            return None
        if self.index < len(self.path) - 1:
            self.index += 1
            self.command = self.path[self.index]
            return None
        self.command = self.goal
        self.waited += 1
        if self.waited > 1 and (self.waited - 1) % SETTLE_STEPS:
            return None
        lag = float(np.abs(self.goal - np.asarray(joints, dtype=float)).max())
        if lag <= (ARRIVED_RAD if self.arrive else PASSING_RAD):
            return "done"
        if self.tries >= SETTLE_TRIES or (self.lag is not None and self.lag - lag < GAIN_RAD):
            return "done" if lag <= PASSING_RAD else "blocked"
        self.lag = lag
        self.tries += 1
        return None

    def errors(self):
        return goals.offset(self.tcp, self.pose)

    def succeeded(self, reason):
        return reason == "done" or self.contact and reason == "blocked"

    def feedback(self):
        distance, angle = self.errors()
        return {"position_error_m": float(distance), "orientation_error_rad": float(angle), "steps": self.steps}

    def result(self, reason, text=None):
        """The action's result: why the goal ended, in words as its message, the measured TCP pose, how far it is
        from the goal's, and how the pose was solved (ik: exact, free roll or position)."""
        errors = self.feedback()
        return {"stop_reason": reason, "pose": [float(value) for value in self.tcp], **errors, "ik": self.kind,
                "message": f"{text or reason}: {errors['position_error_m']:.3f} m and "
                           f"{errors['orientation_error_rad']:.3f} rad from the pose after {self.steps} steps"}


class Grip(goals.Grip):
    """A gripper's goal as the mover ran it: up to GRIP_STEPS steps for fingers that neither arrive nor stall."""

    def observe(self, opening):
        self.opening, self.steps = float(opening), self.steps + 1
        error = abs(self.opening - self.target)
        if error <= goals.GRIP_TOLERANCE:
            return "reached"
        self.errors = [*self.errors[1 - goals.GRIP_WINDOW:], error]
        if len(self.errors) == goals.GRIP_WINDOW and self.errors[0] - min(self.errors[1:]) <= goals.GRIP_PROGRESS:
            return "stalled"
        if self.steps >= GRIP_STEPS:
            return "late"


def grip(name, goal, span):
    """The goal configuration's Grip of a grasp or release goal (kinex_sim.manipulation.grip)."""
    core = goals.grip(name, goal, span)
    active = Grip(core.command[0], core.target, core.grasp)
    return active
