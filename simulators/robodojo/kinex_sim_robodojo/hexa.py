"""The hexashell configuration's arm kinematics: the X5 chain from its URDF, a Levenberg-Marquardt inverse
kinematics that keeps the arm out of the table, straight-line and joint-swing paths, and how many control steps a
path takes. NumPy only: no Isaac and no ROS.

Ported from HexaShell's RoboDojo motion (hexashell/geometry.py, motion/chain.py, motion/ik.py and world.py of
https://github.com/HexaFuture/HexaShell, Apache License 2.0), with its constants. Poses are 4x4 transforms in the
world frame, the table's: z up, the table top at the arms' bases. The grasp point is <side>_gripper/tcp, and the
hand points along its x axis; the fingers close along its y.
"""
from dataclasses import dataclass, field
import math
import xml.etree.ElementTree as ET

import numpy as np

# The table top's extent in world x and y (m): the arms stand on it.
TABLE_X, TABLE_Y = (-.70, .70), (-.60, .50)
# Joint ranges the arms actually reach (rad), joint1..joint6, with a small margin.
JOINT_RANGES = ((-3.1, 3.1), (-.2, 3.1), (0., 3.1), (-1.75, 1.75), (-1.52, 1.52), (-3.1, 3.1))
# The fingertips reach this far beyond the grasp point along the hand's x axis.
TIP_BEYOND = .013
# Metres of position error that weigh as much as one radian of orientation error.
ROT_LENGTH = .12
# A pose counts as reached within these.
POS_TOL, ROT_TOL = .002, math.radians(1.)
# Relative weight of each joint's travel when choosing among solutions (shoulder moves cost more).
TRAVEL_WEIGHTS = np.array([2., 2., 1.5, 1., 1., .5])
# Table clearance (m above the table top) for the arm's joints and for the fingertips.
JOINT_CLEARANCE, TIP_CLEARANCE = .015, .0015
# Straight lines: one waypoint per this much travel or turn; consecutive waypoints may not differ by more than
# LINE_JUMP_RAD in any joint (a singularity).
LINE_STEP_M, LINE_STEP_RAD, LINE_JUMP_RAD = .02, math.radians(8.), .6


# -- rigid-body helpers ----------------------------------------------------------------------------------------
def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def exp_so3(w):
    """Rotation matrix of the rotation vector w (axis times angle, rad)."""
    w = np.asarray(w, float)
    theta = float(np.linalg.norm(w))
    if theta < 1e-12:
        return np.eye(3) + skew(w)
    k = skew(w / theta)
    return np.eye(3) + math.sin(theta) * k + (1. - math.cos(theta)) * (k @ k)


def log_so3(r):
    """Rotation vector of r; well defined up to and including half turns."""
    cos = max(-1., min(1., (float(np.trace(r)) - 1.) / 2.))
    theta = math.acos(cos)
    anti = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if theta < 1e-9:
        return anti / 2.
    if math.pi - theta > 1e-4:
        return anti * (theta / (2. * math.sin(theta)))
    # near a half turn: the axis is the dominant column of (r + I) / 2 = a a^T
    sym = (r + np.eye(3)) / 2.
    i = int(np.argmax(np.diag(sym)))
    axis = sym[:, i] / math.sqrt(max(sym[i, i], 1e-12))
    if float(anti @ axis) < 0:
        axis = -axis
    return axis * theta


def angle_between(a, b):
    """Angle (rad) of the rotation taking a to b."""
    return math.acos(max(-1., min(1., (float(np.trace(a.T @ b)) - 1.) / 2.)))


def slerp(a, b, t):
    return a @ exp_so3(t * log_so3(a.T @ b))


def homogeneous(r, p):
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = r, np.asarray(p, float)
    return t


def quat_matrix(q):
    """Rotation matrix of a quaternion [x, y, z, w]."""
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def matrix_quat(r):
    """The quaternion [x, y, z, w] of a rotation matrix."""
    w = log_so3(np.asarray(r, float))
    angle = float(np.linalg.norm(w))
    if angle < 1e-12:
        return np.array([0., 0., 0., 1.])
    return np.r_[w / angle * math.sin(angle / 2.), math.cos(angle / 2.)]


def matrix(pose):
    """[x, y, z, qx, qy, qz, qw] as a 4x4 transform."""
    return homogeneous(quat_matrix(pose[3:]), pose[:3])


def seven(pose):
    """A 4x4 transform as [x, y, z, qx, qy, qz, qw]."""
    return np.r_[pose[:3, 3], matrix_quat(pose[:3, :3])]


def wrap_deg(a):
    """An angle in degrees wrapped to (-180, 180]."""
    a = math.fmod(a, 360.)
    return a + 360. if a <= -180. else a - 360. if a > 180. else a


# -- the hand's angles -------------------------------------------------------------------------------------------
def rotation_of(pitch, yaw, roll):
    """The hand's rotation in the world for a pitch (0 level, 90 straight down), a yaw (the pointing direction's
    heading: 0 along world +y, away from the robot; +90 along -x) and a roll about the pointing direction, in
    degrees: Rz(90 + yaw) Ry(pitch) Rx(roll)."""
    r = math.radians
    return rot_z(r(90. + yaw)) @ rot_y(r(pitch)) @ rot_x(r(roll))


def angles_of(rot):
    """(pitch, yaw, roll) in degrees of a hand rotation; pointing straight down or up, all the turn about the
    vertical is the yaw and the roll 0."""
    point = rot[:, 0]
    pitch = math.degrees(math.asin(max(-1., min(1., -float(point[2])))))
    if math.hypot(point[0], point[1]) < math.sin(math.radians(1.)):
        close = rot[:, 1]
        return pitch, wrap_deg(math.degrees(math.atan2(-close[1], -close[0]))), 0.
    yaw = math.degrees(math.atan2(point[1], point[0])) - 90.
    rest = (rot_z(math.radians(90. + yaw)) @ rot_y(math.radians(pitch))).T @ rot
    return pitch, wrap_deg(yaw), wrap_deg(math.degrees(math.atan2(rest[2, 1], rest[1, 1])))


def finger_flip(rot):
    """The same pointing direction with the fingers turned half a turn: an empty gripper's twin."""
    return rot @ rot_x(math.pi)


# -- the chain ---------------------------------------------------------------------------------------------------
def urdf_joints(path, names):
    """The revolute joints named, in order, of a URDF: (4x4 origin in the parent link, unit axis) of each."""
    found = {joint.get("name"): joint for joint in ET.parse(path).getroot().iter("joint")}
    out = []
    for name in names:
        origin = found[name].find("origin")
        roll, pitch, yaw = (float(v) for v in origin.get("rpy", "0 0 0").split())
        axis = np.array([float(v) for v in found[name].find("axis").get("xyz").split()])
        out.append((homogeneous(rot_z(yaw) @ rot_y(pitch) @ rot_x(roll), [float(v) for v in origin.get("xyz", "0 0 0").split()]),
                    axis / np.linalg.norm(axis)))
    return out


class ArmChain:
    """One arm: its base's pose in the world, its six revolute joints up to the flange, and its grasp point, a
    fixed point of the flange. table_z is the table top under it."""

    def __init__(self, name, base, joints, tcp, table_z, ranges=JOINT_RANGES):
        self.name, self.base, self.joints = name, np.asarray(base, float), joints
        self.tcp = np.asarray(tcp, float)  # the grasp point in the flange's frame
        self.tip = self.tcp + [TIP_BEYOND, 0., 0.]  # the fingertips
        self.table_z = float(table_z)
        self.low, self.high = (np.array(side) for side in zip(*ranges))

    def frames(self, q):
        """World frames of link1 .. link6 for joint angles q."""
        t, out = self.base, []
        for (origin, axis), angle in zip(self.joints, q):
            t = t @ origin @ homogeneous(exp_so3(axis * float(angle)), [0., 0., 0.])
            out.append(t)
        return out

    def flange(self, q):
        return self.frames(q)[-1]

    def at(self, flange, point=None):
        """A fixed point of the flange (the grasp point by default) as a pose turned as the flange is."""
        out = flange.copy()
        out[:3, 3] = flange[:3, 3] + flange[:3, :3] @ (self.tcp if point is None else point)
        return out

    def grasp_pose(self, q):
        return self.at(self.flange(q))

    def jacobian(self, q):
        """(the grasp point's 6x6 world Jacobian, its pose)."""
        frames = self.frames(q)
        tip = self.at(frames[-1])
        p, jac = tip[:3, 3], np.zeros((6, 6))
        for i, ((_, axis), frame) in enumerate(zip(self.joints, frames)):
            a = frame[:3, :3] @ axis
            jac[:3, i], jac[3:, i] = np.cross(a, p - frame[:3, 3]), a
        return jac, tip

    def clip(self, q):
        return np.clip(np.asarray(q, float), self.low, self.high)

    def within_range(self, q, slack=1e-6):
        q = np.asarray(q, float)
        return bool(np.all(q >= self.low - slack) and np.all(q <= self.high + slack))

    def link_points(self, q, spacing=.02):
        """Points about spacing apart along the arm's centre line, from joint 1 to the fingertips: always the
        same number, in the same order."""
        frames = self.frames(q)
        corners = [f[:3, 3] for f in frames] + [self.at(frames[-1], self.tip)[:3, 3]]
        out = [corners[0]]
        for a, b in zip(corners, corners[1:]):
            n = max(1, math.ceil(float(np.linalg.norm(b - a)) / spacing))
            out.extend(a + (b - a) * (k / n) for k in range(1, n + 1))
        return np.array(out)

    def over_table(self, p):
        return TABLE_X[0] <= p[0] <= TABLE_X[1] and TABLE_Y[0] <= p[1] <= TABLE_Y[1]

    def clearance_problems(self, q):
        """Ways joint angles q would put the arm into the table (empty when clear)."""
        frames, problems = self.frames(q), []
        for name, frame in list(zip(("shoulder", "upper arm", "elbow", "forearm", "wrist", "flange"), frames))[1:]:
            if self.over_table(frame[:3, 3]) and frame[2, 3] < self.table_z + JOINT_CLEARANCE:
                problems.append(f"{name} below the table top")
        tip = self.at(frames[-1], self.tip)[:3, 3]
        if self.over_table(tip) and tip[2] < self.table_z + TIP_CLEARANCE:
            problems.append("fingertips into the table")
        return problems

    def lowest_z(self, rotation):
        """The lowest grasp-point height (to the mm above) at which the fingertips and the flange clear the
        table, with the hand turned by rotation."""
        down = -float(rotation[2, 0])  # 1 pointing straight down, 0 level
        tips = self.table_z + TIP_CLEARANCE + TIP_BEYOND * max(down, 0.)
        flange = self.table_z + JOINT_CLEARANCE + float((rotation @ self.tcp)[2])
        return math.ceil(max(tips, flange) * 1000. - 1e-6) / 1000.


def arm_gap(points_a, points_b):
    """The closest distance between two arms' centre lines (from link_points). The links and grippers are thick:
    arms whose centre lines are 6-8 cm apart touch."""
    return float(np.min(np.linalg.norm(points_a[:, None, :] - points_b[None, :, :], axis=2)))


# -- inverse kinematics --------------------------------------------------------------------------------------
@dataclass
class Solution:
    q: np.ndarray
    pos_err: float
    rot_err: float
    problems: list = field(default_factory=list)

    @property
    def reached(self):
        return self.pos_err <= POS_TOL and self.rot_err <= ROT_TOL

    @property
    def clear(self):
        return not self.problems


def pose_error(target, current):
    """[dp (m); rotation vector taking current to target, in the world (rad)]."""
    return np.concatenate([target[:3, 3] - current[:3, 3], log_so3(target[:3, :3] @ current[:3, :3].T)])


def refine(chain, target, q0, iterations=160):
    """Levenberg-Marquardt from q0 toward the grasp-point pose target, with Marquardt's diagonal scaling and an
    adaptive damping factor; joint ranges are kept by clipping every step."""
    scale = np.array([1., 1., 1., ROT_LENGTH, ROT_LENGTH, ROT_LENGTH])
    q = chain.clip(q0)
    jac, pose = chain.jacobian(q)
    err = pose_error(target, pose)
    cost, damping = float(np.sum((scale * err) ** 2)), 1e-3
    for _ in range(iterations):
        if np.linalg.norm(err[:3]) < 2e-4 and np.linalg.norm(err[3:]) < math.radians(.05):
            break
        jw, ew = jac * scale[:, None], err * scale
        h = jw.T @ jw
        step = np.linalg.solve(h + damping * (np.diag(np.diag(h)) + 1e-9 * np.eye(6)), jw.T @ ew)
        big = float(np.max(np.abs(step)))
        if big > .4:
            step *= .4 / big
        trial = chain.clip(q + step)
        trial_jac, trial_pose = chain.jacobian(trial)
        trial_err = pose_error(target, trial_pose)
        trial_cost = float(np.sum((scale * trial_err) ** 2))
        if trial_cost < cost:
            q, jac, err, cost = trial, trial_jac, trial_err, trial_cost
            damping = max(damping / 4., 1e-7)
        else:
            damping = min(damping * 6., 1e4)
            if damping >= 1e4:
                break
    return Solution(q, float(np.linalg.norm(err[:3])), float(np.linalg.norm(err[3:])), chain.clearance_problems(q))


def travel(q_from, q_to):
    return float(np.sum(TRAVEL_WEIGHTS * np.abs(np.asarray(q_to) - np.asarray(q_from))))


def seeds_for(chain, current, extra=(), count=6):
    """Starting configurations: the current one, its wrist half-turned, extras, perturbations."""
    current = np.asarray(current, float)
    out = [current.copy()]
    for turn in (math.pi, -math.pi):
        q = current.copy()
        q[5] += turn
        if chain.within_range(q):
            out.append(q)
    out.extend(np.asarray(q, float) for q in extra)
    rng = np.random.default_rng(7)
    for _ in range(count):
        out.append(chain.clip(current + rng.normal(0., .7, 6)))
    return out


def solve(chain, target, current, extra_seeds=()):
    """The best solution for target from several seeds, and every solution found. Best: reached and clear with
    the least travel; failing that the closest miss (clear misses before ones into the table)."""
    found = []
    for seed in seeds_for(chain, current, extra_seeds):
        sol = refine(chain, target, seed)
        found.append(sol)
        if sol.reached and sol.clear and travel(current, sol.q) < 1.:
            break  # an easy nearby solution: no need to search further
    good = [s for s in found if s.reached and s.clear]
    if good:
        return min(good, key=lambda s: travel(current, s.q)), found
    return min(found, key=lambda s: (not s.clear, s.pos_err + ROT_LENGTH * s.rot_err)), found


# -- paths -------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Speed:
    """Per-step limits of a motion: at its ends, and in its middle (cruise). ramp steps at each end run at the end
    limits, the ones between at the cruise limits, when that takes fewer steps. Lines are solved at waypoints
    every fine_m and fine_rad; steps fall between them."""
    line_m: float = LINE_STEP_M
    line_rad: float = LINE_STEP_RAD
    cruise_m: float = LINE_STEP_M
    cruise_rad: float = LINE_STEP_RAD
    joint: float = .15
    joint_cruise: float = .15
    ramp: int = 2
    fine_m: float = LINE_STEP_M
    fine_rad: float = LINE_STEP_RAD

    @property
    def uniform(self):
        return (self.cruise_m <= self.line_m and self.cruise_rad <= self.line_rad and self.joint_cruise <= self.joint
                and self.fine_m == self.line_m and self.fine_rad == self.line_rad)


# gentle: every step at the end limits; fast: faster in the middle of long motions.
GENTLE = Speed()
FAST = Speed(cruise_m=.04, cruise_rad=math.radians(12.), joint_cruise=.22, fine_m=.01, fine_rad=math.radians(4.))


@dataclass
class Path:
    waypoints: list  # joint configurations, the first is the start
    kind: str  # "line" or "swing"
    dist: float = 0.  # a line's travel (m) and turn (rad)
    turn: float = 0.
    legs: list = field(default_factory=list)  # a line's travel and turn from each waypoint to the next, as solved


def line_path(chain, q_start, goal_q, goal_pose, speed=GENTLE):
    """A straight line of the grasp point from where q_start puts it to goal_pose, solved waypoint by waypoint
    from the previous solution: (path, "") or (None, why)."""
    start_pose = chain.grasp_pose(q_start)
    dist = float(np.linalg.norm(goal_pose[:3, 3] - start_pose[:3, 3]))
    turn = angle_between(start_pose[:3, :3], goal_pose[:3, :3])
    n = max(1, math.ceil(dist / speed.fine_m), math.ceil(turn / speed.fine_rad))
    q = np.asarray(q_start, float)
    out, legs, here = [q.copy()], [], start_pose
    for i in range(1, n + 1):
        t = i / n
        pose = homogeneous(slerp(start_pose[:3, :3], goal_pose[:3, :3], t),
                           (1 - t) * start_pose[:3, 3] + t * goal_pose[:3, 3])
        sol = refine(chain, pose, q, iterations=60)
        if i == n and float(np.max(np.abs(sol.q - goal_q))) < .05:
            # the same branch: end exactly on the goal the solver chose and checked
            goal_q = np.asarray(goal_q, float)
            sol = Solution(goal_q.copy(), 0., 0., chain.clearance_problems(goal_q))
        if not (sol.pos_err <= .004 and sol.rot_err <= math.radians(3.)):
            return None, f"the straight line leaves the arm's reach {100 * t:.0f}% of the way"
        if sol.problems:
            return None, f"the straight line runs into the table ({sol.problems[0]}) {100 * t:.0f}% of the way"
        if float(np.max(np.abs(sol.q - q))) > LINE_JUMP_RAD:
            return None, f"the straight line passes a wrist singularity {100 * t:.0f}% of the way"
        q = sol.q
        out.append(q.copy())
        there = chain.grasp_pose(q)
        legs.append((float(np.linalg.norm(there[:3, 3] - here[:3, 3])), angle_between(here[:3, :3], there[:3, :3])))
        here = there
    return Path(out, "line", dist, turn, legs), ""


def swing_path(chain, q_start, goal_q, samples=12):
    """Joints interpolated directly from start to goal, the grasp point moving on a curve: (path, "") or
    (None, why)."""
    q0, q1 = np.asarray(q_start, float), np.asarray(goal_q, float)
    for i in range(1, samples):
        problems = chain.clearance_problems(q0 + (q1 - q0) * (i / samples))
        if problems:
            return None, f"a direct joint swing would put the {problems[0]} on the way"
    return Path([q0.copy(), q1.copy()], "swing"), ""


def swing_curve(chain, q_start, goal_q, samples=24):
    """The grasp point on a direct joint swing: (the farthest it gets from the straight line between the ends, how
    far it dips below the lower end), in metres."""
    q0, q1 = np.asarray(q_start, float), np.asarray(goal_q, float)
    a, b = chain.grasp_pose(q0)[:3, 3], chain.grasp_pose(q1)[:3, 3]
    ab = b - a
    length2, floor, off, dip = float(ab @ ab), min(float(a[2]), float(b[2])), 0., 0.
    for i in range(1, samples):
        p = chain.grasp_pose(q0 + (q1 - q0) * (i / samples))[:3, 3]
        t = 0. if length2 < 1e-12 else min(1., max(0., float((p - a) @ ab) / length2))
        off, dip = max(off, float(np.linalg.norm(p - (a + t * ab)))), max(dip, floor - float(p[2]))
    return off, dip


def to_actions(path, max_step):
    """Joint targets, one per step, no joint moving more than max_step rad per step."""
    out = []
    for a, b in zip(path.waypoints[:-1], path.waypoints[1:]):
        n = max(1, math.ceil(float(np.max(np.abs(b - a))) / max_step))
        out.extend(a + (b - a) * (i / n) for i in range(1, n + 1))
    return out


def actions_for(path, speed):
    """Joint targets, one per step, for path at speed."""
    if speed.uniform or (path.kind == "line" and path.dist == 0. and path.turn == 0.):
        return to_actions(path, speed.joint)
    if path.kind == "line":
        return _line_actions(path, speed)
    out = []
    for a, b in zip(path.waypoints[:-1], path.waypoints[1:]):
        big = float(np.max(np.abs(b - a)))
        out.extend(a + (b - a) * t for t in _profile(big / speed.joint, big / speed.joint_cruise, speed.ramp))
    return out


def _profile(ends, fast, ramp):
    """Where a motion's steps end, as fractions of it: ends and fast are its length in end-limit and in
    cruise-limit steps. Without a saving, every step is an end-limit one, evenly spread."""
    plain = max(1, math.ceil(ends))
    if ends > 2 * ramp:
        a = ramp / ends  # the share of the motion in each end's ramp
        n_mid = max(1, math.ceil((1. - 2. * a) * fast))
        if 2 * ramp + n_mid < plain:
            marks = [a * i / ramp for i in range(1, ramp + 1)]
            marks += [a + (1. - 2. * a) * i / n_mid for i in range(1, n_mid + 1)]
            marks += [1. - a + a * i / ramp for i in range(1, ramp + 1)]
            marks[-1] = 1.
            return marks
    return [i / plain for i in range(1, plain + 1)]


def _line_actions(path, speed):
    """A line's steps, placed by cost along its waypoints: each leg costs the largest of its travel, turn and
    joint move over one step's limits, a step ends where the cost since the last one reaches 1, and what one leg
    leaves over is carried into the next."""
    n = len(path.waypoints) - 1
    legs = np.asarray(path.legs, float) if path.legs else np.tile([path.dist / n, path.turn / n], (n, 1))
    sums = legs.sum(axis=0)  # the legs as solved, less up to 0.1 % of solver noise
    legs = legs * np.clip(np.divide([path.dist, path.turn], sums, out=np.ones(2), where=sums > 0), .999, 1.)
    moves = np.max(np.abs(np.diff(np.asarray(path.waypoints), axis=0)), axis=1)

    def cost(m, rad, joint):  # in steps, at each waypoint
        return np.concatenate([[0.], np.cumsum(np.maximum.reduce([legs[:, 0] / m, legs[:, 1] / rad, moves / joint]))])
    ends = cost(speed.line_m, speed.line_rad, speed.joint)
    fast = cost(speed.cruise_m, speed.cruise_rad, speed.joint_cruise)
    index = np.arange(n + 1.)
    total, ramp = float(ends[-1]), speed.ramp
    plain = max(1, math.ceil(total - 1e-9))
    marks = np.interp(total * np.arange(1, plain + 1) / plain, ends, index)
    if total > 2 * ramp:
        a, b = np.interp([ramp, total - ramp], ends, index)  # where the ramps end
        lo, hi = np.interp([a, b], index, fast)
        n_mid = max(1, math.ceil(hi - lo - 1e-9))
        if 2 * ramp + n_mid < plain:
            marks = np.concatenate([np.interp(np.arange(1., ramp + 1), ends, index),
                                    np.interp(lo + (hi - lo) * np.arange(1, n_mid + 1) / n_mid, fast, index),
                                    np.interp(total - ramp + np.arange(1., ramp + 1), ends, index)])
    return [_along(path.waypoints, s / n) for s in marks[:-1]] + [path.waypoints[-1].copy()]


def _along(waypoints, t):
    """Joints a fraction t of the way along evenly spaced waypoints."""
    n = len(waypoints) - 1
    if t >= 1.:
        return waypoints[-1].copy()
    x = max(t, 0.) * n
    i = min(int(x), n - 1)
    return waypoints[i] + (waypoints[i + 1] - waypoints[i]) * (x - i)


def stretch(actions, start, n):
    """The same path in n steps (the slower of two arms in step sets the pace); never fewer."""
    if not actions or len(actions) >= n:
        return actions
    points = np.vstack([start, *actions])
    where = np.linspace(0., len(actions), n + 1)[1:]
    low = np.minimum(where.astype(int), len(actions) - 1)
    share = (where - low)[:, None]
    return list(points[low] * (1. - share) + points[low + 1] * share)

