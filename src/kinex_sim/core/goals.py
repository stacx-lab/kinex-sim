"""Device goals after uni-robot-agent's move, grasp and release tools, shared by the backends that serve them as
custom_interfaces/action/Json actions: a move steps a gripper's TCP toward a pose in a gear's steps until it is
there, and a grasp or a release runs the fingers until they arrive or stop. No ROS and no simulator: poses are
[x, y, z, qx, qy, qz, qw] in an arm's base, openings are fractions of the grip, 0 closed to 1 open, and a goal, its
feedback and its result are JSON objects.

A backend gives Motion its TCP's offset from the flange (Motion.radius, the offset's length, bounds a turn's
sweep) and judges each goal after each control step by what it measures."""
import numpy as np

from .commands import CommandBuffer, slerp

# The gears, uni-robot-agent's motion profiles: the most a control step moves the TCP (m), and how near its pose the
# TCP has reached it (m, rad).
PROFILES = {"standard": (.04, .03, .1), "approach": (.04, .02, .05), "precision": (.01, .005, .05)}
# uni-robot-agent's bounds on a goal's own tolerances (m, rad), which replace its gear's, and on its steps.
LIMITS = {"position_tolerance_m": (.001, .1), "orientation_tolerance_rad": (.02, .5)}
MAX_STEPS = 24
# A reason's words in a result's message, where they differ from the reason.
WORDS = {"max_steps": "reached max_steps"}
FIELDS = ("pose", "profile", *LIMITS, "max_steps")
# A TCP that gains too little on its pose over this many steps has stalled.
WINDOW = 4
# A TCP whose distance from its pose, in m plus this weight of its rad, grows by more than SLIP on each of two steps
# running is diverging.
ANGLE_WEIGHT, SLIP = .1, .01


def offset(a, b):
    """Distance (m) and angle (rad) between poses with unit quaternions."""
    return np.array([np.linalg.norm(b[:3] - a[:3]), 2 * np.arccos(min(1., abs(a[3:] @ b[3:])))])


def rotate(q, v):
    """v turned by the unit quaternion q, [x, y, z, w]."""
    return v + 2 * np.cross(q[:3], np.cross(q[:3], v) + q[3] * v)


def tcp(pose, tool):
    """The TCP pose of a flange pose, for a TCP at tool in the flange frame, turned as the flange is."""
    return np.r_[pose[:3] + rotate(pose[3:], tool), pose[3:]]


def flange(pose, tool):
    """The flange pose of a TCP pose, for a TCP at tool in the flange frame."""
    return np.r_[pose[:3] - rotate(pose[3:], tool), pose[3:]]


class Motion:
    """A TCP's goal: each step commands a pose at most the gear's step from the measured one, so a blocked TCP is
    never driven far past where it is. Judged after each step, never before the first, the goal succeeds when the
    TCP is within the tolerance of its pose (reached) or has taken max_steps steps (max_steps), and fails when it
    diverges or stalls. command is what the goal commands its arm, as its backend sets it.

    The TCP steps toward target: the goal's pose, or once recovered a pose near it that the arm can reach.
    Progress is measured against target, arrival always against the goal's own pose. A subclass sets radius, the
    TCP's distance from the flange, and may set MAX_STEPS, the most steps a goal may take (its default)."""

    radius = None
    MAX_STEPS = MAX_STEPS

    def __init__(self, pose, goal, profile, tolerance=None, max_steps=None):
        if self.radius is None:
            raise TypeError("a Motion's class states its TCP's radius")
        self.reach, *default = PROFILES[profile]
        self.pose, self.goal, self.target, self.profile = np.asarray(pose), goal, goal, profile
        self.tolerance = np.array(default if tolerance is None else tolerance)
        self.max_steps = self.MAX_STEPS if max_steps is None else max_steps
        self.steps, self.command = -1, None  # observed once before its first step
        self.recovery = None  # None until a pose near the goal is sought, then whether one was found
        self._track()

    def _track(self):
        """Start measuring progress toward target."""
        self.gaps, self.score, self.worse = [], offset(self.pose, self.target) @ (1., ANGLE_WEIGHT), 0

    def recover(self, pose):
        """Step toward pose, one the arm can reach within the goal's tolerance, from now on."""
        self.target, self.recovery = np.asarray(pose), True
        self._track()

    def reference(self):
        """The pose to command for the next step, uni-robot-agent's waypoint: the TCP turns toward target at most
        as far as sweeps the flange through half the gear's step, and moves on the straight line to target by what
        the sweep leaves of the step."""
        angle = offset(self.pose, self.target)[1]
        turn = min(angle, 2 * np.arcsin(min(1., self.reach / (4 * self.radius))))
        way = self.target[:3] - self.pose[:3]
        reach = max(0., self.reach - 2 * self.radius * np.sin(turn / 2))
        return np.r_[self.pose[:3] + way * min(1., reach / max(np.linalg.norm(way), 1e-9)),
                     slerp(self.pose[3:], self.target[3:], turn / max(angle, 1e-9))]

    def observe(self, pose):
        """Take the pose measured after a step, or before the first: why the goal ends, or None while it goes on."""
        self.pose, self.steps = np.asarray(pose), self.steps + 1
        if not self.steps:
            return None
        if np.all(offset(self.pose, self.goal) <= self.tolerance):
            return "reached"
        gap = offset(self.pose, self.target)
        score = gap @ (1., ANGLE_WEIGHT)
        self.worse, self.score = (self.worse + 1 if score > self.score + SLIP else 0), score
        if self.worse >= 2:
            return "diverging"
        self.gaps = [*self.gaps[1 - WINDOW:], gap]
        if len(self.gaps) == WINDOW and np.all(self.gaps[0] - np.min(self.gaps[1:], axis=0) <= .1 * self.tolerance):
            return "stalled"
        if self.steps >= self.max_steps:
            return "max_steps"

    def succeeded(self, reason):
        return reason in ("reached", "max_steps")

    def feedback(self):
        distance, angle = offset(self.pose, self.goal)
        return {"position_error_m": float(distance), "orientation_error_rad": float(angle), "steps": self.steps}

    def result(self, reason, text=None):
        """The action's result: why the goal ended, in words as its message, the measured TCP pose, how far it is
        from the goal's, and whether the TCP went for a pose near the goal's that the arm could reach."""
        errors = self.feedback()
        return {"stop_reason": reason, "pose": [float(value) for value in self.pose], **errors,
                "recovered": bool(self.recovery),
                "message": f"{text or WORDS.get(reason, reason)}: {errors['position_error_m']:.3f} m and "
                           f"{errors['orientation_error_rad']:.3f} rad from the pose after {self.steps} steps"}


def motion(goal, pose, kind):
    """The Motion (of class kind) of a goal, the action's object {pose, profile, position_tolerance_m,
    orientation_tolerance_rad, max_steps} with uni-robot-agent's defaults and bounds (max_steps' kind.MAX_STEPS),
    for the TCP measured at pose. A ValueError says why it is none."""
    if not isinstance(goal, dict) or set(goal) - set(FIELDS) or "pose" not in goal:
        raise ValueError(f"a move goal is {{{', '.join(FIELDS)}}}, not {sorted(goal) if isinstance(goal, dict) else goal!r}")
    profile = goal.get("profile", "standard")
    if profile not in PROFILES:
        raise ValueError(f"profile is one of {', '.join(PROFILES)}")
    tolerance = []
    for name, default, (low, high) in zip(LIMITS, PROFILES[profile][1:], LIMITS.values()):
        value = goal.get(name, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
            raise ValueError(f"{name} is a number from {low:g} to {high:g}")
        tolerance.append(float(value))
    most = kind.MAX_STEPS
    steps = goal.get("max_steps", most)
    if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= most:
        raise ValueError(f"max_steps is an integer from 1 to {most}")
    return kind(pose, CommandBuffer.unit_pose(goal["pose"], "goal pose"), profile, tolerance, steps)


# How near its target an opening has reached it: about 2 mm of an ARX X5's pad gap.
GRIP_TOLERANCE = .02
# Fingers that gain less than this on their target over GRIP_WINDOW steps have stalled.
GRIP_PROGRESS = .005
GRIP_WINDOW = 8
# Control steps a grip goal has for fingers that neither arrive nor stall.
GRIP_STEPS = 24


class Grip:
    """A gripper's goal: it commands the grip to command and ends when the opening is within GRIP_TOLERANCE of
    target (reached), when the fingers stall, or after GRIP_STEPS. target is command within what the fingers can
    reach: a closed command lies past the finger stop, to squeeze. A grasp that stalls has succeeded: the fingers
    stopped on what is between them. Openings are fractions, 0 closed to 1 open."""

    def __init__(self, command, target, grasp):
        self.command, self.target, self.grasp = [command], target, grasp
        self.steps, self.errors, self.opening = -1, [], None  # observed once before its first step

    def observe(self, opening):
        """Take the opening measured after a step, or before the first: why the goal ends, or None while it goes on."""
        self.opening, self.steps = float(opening), self.steps + 1
        error = abs(self.opening - self.target)
        if error <= GRIP_TOLERANCE:
            return "reached"
        self.errors = [*self.errors[1 - GRIP_WINDOW:], error]
        if len(self.errors) == GRIP_WINDOW and self.errors[0] - min(self.errors[1:]) <= GRIP_PROGRESS:
            return "stalled"
        if self.steps >= GRIP_STEPS:
            return "late"

    def succeeded(self, reason):
        return reason == "reached" or self.grasp and reason == "stalled"

    def feedback(self):
        return {"opening": self.opening, "steps": self.steps}

    def result(self, reason, text=None):
        """The action's result: why the goal ended (reached, stalled, late, unsafe_motion or ended), in words as
        its message, and the measured opening."""
        return {"stop_reason": reason, **self.feedback(),
                "message": f"{text or reason}: opening {self.opening:.3f} after {self.steps} steps"}


def grip(name, goal, span):
    """The Grip of a grasp goal, which closes, or of a release goal, the object {opening}, which opens to it, fully
    by default. span is the least and greatest opening the fingers can reach. A ValueError says why it is none."""
    if not isinstance(goal, dict):
        raise ValueError(f"a {name} goal is an object, not {goal!r}")
    if name == "grasp":
        if goal:
            raise ValueError(f"a grasp goal has no fields, not {sorted(goal)}")
        return Grip(0., float(span[0]), True)
    opening = goal.get("opening", 1.)
    if set(goal) - {"opening"} or isinstance(opening, bool) or not isinstance(opening, (int, float)) or not 0 <= opening <= 1:
        raise ValueError("a release goal is {opening}, an opening from 0 (closed) to 1 (open)")
    return Grip(float(opening), float(np.clip(opening, *span)), False)
