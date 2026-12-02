"""The hexashell configuration's goals: the arm's move and push, the gripper's grasp and release, the base's drive
and the torso's move, with the arm's guards against a straightening elbow and a strained motor.

The motions are HexaShell's RoboCasa controls (hexashell/benches/arm.py and benches/robocasa/control.py of
https://github.com/HexaFuture/HexaShell, Apache License 2.0), with their constants, rewritten to advance one
control step at a time: each goal is a generator that yields before every step and returns its result, where
HexaShell's loops stepped the simulator themselves. No ROS: a goal and its result are the objects of the Json
action, poses are [x, y, z, qx, qy, qz, qw] of gripper/tcp in arm/base, and base poses are (x, y, yaw) in
base/odom.

Arm. A motion moves the grip site through its poses on straight lines while it turns, rest to rest on one
trapezoidal profile (at most ARM_SPEED, ARM_ACCEL and ARM_TURN, or a lower speed asked for), slower where the way
ahead leaves the elbow little room. OSC_POSE (kp 150, critically damped) lags a moving goal by kd/kp = 0.16 s
and does not compensate a held load, so each step's delta aims past the planned pose: feed-forward of the plan's
velocity and acceleration, damping of the hand's velocity error, and while plan and hand rest a slow integral of
what is left. A motion is blocked when the hand stays behind its plan without keeping up with it, or far from
its goal without closing in. It also stops when the elbow straightens to within STRETCH_STOP of straight
(stretched) or a motor reaches its torque limit with the elbow open wider than a right angle (strained), and the
arm then gives way: back along its joints, or with the hand pulled toward the shoulder. Between goals the arm
holds the pose it last reached in arm/base, under the same two guards.
"""
import math

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

#: control period of the environment (20 Hz)
DT = 0.05
ARM_SPEED = 0.25  # m/s of the grasp point
ARM_ACCEL = 1.0  # m/s^2
ARM_TURN = math.radians(60.0)  # rad/s of the hand
MIN_SPEED = 0.01  # m/s: the slowest a motion may ask for
FEEDFORWARD = 0.75
DAMP = 0.15  # s
REST = (0.01, math.radians(3.0))  # m/s, rad/s: the hand is still
KI = 0.1
I_ZONE = (0.015, math.radians(4.0))
I_MAX = (0.03, math.radians(10.0))
BEHIND = (0.02, math.radians(8.0))  # behind the plan by this much while not keeping up: blocked
FAR_BEHIND = (0.06, math.radians(20.0))  # after the plan, this far from the goal and not closing in: blocked
VERY_FAR = (0.12, math.radians(40.0))  # this far behind the plan: blocked, keeping up or not
KEEP_UP = 0.3  # share of the planned speed
CLOSING = 0.95
BLOCKED_STEPS = 5
#: a motion or a hold stops when the elbow straightens to less than this (rad) short of straight, or would within
#: STRETCH_AHEAD (s) at the speed the wrist moves out
STRETCH_STOP = math.radians(15.0)
STRETCH_AHEAD = 0.15
#: a motion goes slower where its way from there to SLOW_AHEAD (m) on leaves the elbow less room than SLOW_ROOM:
#: down to SLOWEST of the arm's speeds at SLOWEST_ROOM and less
SLOW_ROOM = math.radians(50.0)
SLOWEST_ROOM = math.radians(40.0)
SLOWEST = 0.4
SLOW_AHEAD = 0.1
ROOM_SAMPLES = 32
#: a motor at this share of its torque limit strains; with the elbow bent less than STRAIN_BEND short of straight
#: the arm then gives way: the hand goes GIVE_WAY_M toward the shoulder, then holds until the joints rest
STRAIN = 0.99
STRAIN_BEND = math.radians(90.0)
GIVE_WAY_M = 0.05
GIVE_WAY_STEPS = 20
#: a stretched elbow gives way back along its joints toward where the motion started, until it is this much more
#: bent, at GIVE_WAY_SPEED of the arm's speeds; when that would bend it less than GIVE_WAY_MIN, the hand is pulled in
GIVE_WAY_BEND = math.radians(20.0)
GIVE_WAY_MIN = math.radians(5.0)
GIVE_WAY_SPEED = 0.6
#: a motion ends once the hand is within this of its goal (the RoboCasa settle of HexaShell: no wait for rest),
#: or when its lag shrank by less than STALL_SHARE over STALL_STEPS steps
ARRIVED = (0.01, math.radians(3.0))
SETTLE_STEPS = 40
STALL_STEPS, STALL_SHARE = 5, 0.9
#: the gripper's level moves this far per step; the fingers are still below FINGERS_STILL (m/s)
GRIP_STEP = 0.2
FINGERS_STILL = 0.02
GRIP_STEPS_MAX = 20
FINGER_STROKE_M = 0.08
#: fingers that stop closing farther apart than this hold something (m); a light hold is empty within EASED_EMPTY_M
#: of the gap the fingers are set at
HOLD_MIN_M = 0.004
EASED_EMPTY_M = 0.002
#: push: cycles of PRESS_CHUNK steps, each holding one goal. The touch first goes TOUCH_STEP a cycle along the push
#: until two cycles running advance less than TOUCH_MOVED each (TOUCH_MAX at most); then each goal lies the press
#: past the hand, deeper by PRESS_GROW every 4 cycles while the part turns less than PRESS_SLOW in 4; the part's
#: angle grows by at most PRESS_FOLLOW a cycle and shrinks by at most PRESS_BACK; stalled after PRESS_STALL cycles
#: at the deepest press without PRESS_GAIN; the hand's track adds a point every TRACK_STEP, and the circle fitted
#: to it moves the hinge line by FIT_SHIFT at most, to a radius of FIT_RADIUS at least; the hand turns no further
#: while it is TURN_LAG from its asked turn; it slid off when its distance from the hinge changed by SLID_M
PRESS_CHUNK = 4
PRESS_RANGE = (0.01, 0.05)
PRESS_GROW = 0.005
PRESS_SLOW = math.radians(6.0)
PRESS_FOLLOW = math.radians(8.0)
PRESS_BACK = math.radians(5.0)
PRESS_STALL = 12
PRESS_GAIN = math.radians(2.0)
PRESS_CYCLES = 200
TOUCH_STEP = 0.01
TOUCH_MOVED = 0.004
TOUCH_MAX = 0.12
TRACK_STEP = 0.003
FIT_PULL = 0.03
FIT_SHIFT = 0.15
FIT_RADIUS = 0.05
TURN_LAG = math.radians(15.0)
SLID_M = 0.03
TILT_MAX = math.radians(60.0)
#: the base: a trapezoidal path of its three joints, then a settle on the joint error
BASE_SPEED = 0.4
BASE_ACCEL = 0.8
BASE_TURN = 1.0
BASE_TURN_ACCEL = 2.0
BASE_GAIN = 4.0
BASE_SETTLE_GAIN = 10.0
BASE_SETTLE_STEPS = 20
BASE_TOL = (0.01, math.radians(1.0))
BASE_STUCK = (0.002, math.radians(0.5), 10)  # moved less than this over that many steps: blocked
BASE_OFF = (0.03, math.radians(3.0), 3)  # this far off the planned pose for that many steps: pushed
BASE_MIN_SPEED = 1e-3
DRIVE_MAX_M = 4.0
BASE_JOINTS = ('mobilebase0_joint_mobile_forward', 'mobilebase0_joint_mobile_side', 'mobilebase0_joint_mobile_yaw')
#: the torso: its target moves at most TORSO_SPEED; it has arrived within TORSO_TOL, at rest
TORSO_SPEED = 0.1
TORSO_MIN_SPEED = 0.01
TORSO_TOL = 0.003
TORSO_STALL = (0.001, 10)  # gained less than this (m) over that many steps after its target arrived: stalled
#: indices among the arm's joints of the Panda's joints 2 (shoulder), 4 (elbow), 6 (wrist) and 7
SHOULDER_J, ELBOW_J, WRIST_J, LAST_J = 1, 3, 5, 6

ARM_FIELDS = {'move': ('pose', 'poses', 'speed_m_s'),
              'push': ('center', 'axis', 'angle_rad', 'direction', 'press_m', 'tilt_rad')}


class Refused(ValueError):
    """A goal that is none: it ends as it starts, commanding nothing."""


# -- rotations and poses -------------------------------------------------------------------------------------
def rotvec(r):
    """Axis times angle of a rotation matrix."""
    return Rotation.from_matrix(np.asarray(r, float)).as_rotvec()


def rotation(v):
    """Rotation matrix of an axis-angle vector."""
    return Rotation.from_rotvec(np.asarray(v, float)).as_matrix()


def turn_between(a, b):
    """Angle (rad) between two rotation matrices."""
    return float(np.linalg.norm(rotvec(b @ a.T)))


def matrix(pose):
    """[x, y, z, qx, qy, qz, qw] as a 4x4 transform."""
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = Rotation.from_quat(pose[3:]).as_matrix(), pose[:3]
    return out


def seven(pose):
    """A 4x4 transform as [x, y, z, qx, qy, qz, qw]."""
    return np.r_[pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_quat()]


def _clip_norm(v, limit):
    n = float(np.linalg.norm(v))
    return v if n <= limit else v * (limit / n)


def _wrap(a):
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


def _rot2(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def number(goal, name, low, high, default=None):
    """A goal's number within [low, high], or its default."""
    value = goal.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
            or not low <= value <= high:
        raise Refused(f'{name} is a number from {low:g} to {high:g}')
    return float(value)


def vector(goal, name, size, default=None):
    value = goal.get(name, default)
    try:
        out = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        out = None
    if out is None or out.shape != (size,) or not np.all(np.isfinite(out)):
        raise Refused(f'{name} is {size} numbers')
    return out


def unit_pose(value, name):
    pose = vector({name: value}, name, 7)
    norm = float(np.linalg.norm(pose[3:]))
    if norm < 1e-6:
        raise Refused(f'{name} needs a unit quaternion')
    return np.r_[pose[:3], pose[3:] / norm]


def fields(goal, allowed, what):
    if set(goal) - set(allowed):
        raise Refused(f'a {what} goal is {{{", ".join(allowed)}}}, not {sorted(goal)}')


# -- paths ---------------------------------------------------------------------------------------------------
def trapezoid(length, speed, accel):
    """(duration, distance(t)) of a rest-to-rest profile over length."""
    if length <= 0.0:
        return 0.0, lambda t: 0.0
    if length < speed * speed / accel:
        ramp = math.sqrt(length / accel)
        peak, duration = accel * ramp, 2.0 * ramp
    else:
        ramp = speed / accel
        peak, duration = speed, length / speed + ramp

    def distance(t):
        if t <= 0.0:
            return 0.0
        if t < ramp:
            return 0.5 * accel * t * t
        if t < duration - ramp:
            return 0.5 * accel * ramp * ramp + peak * (t - ramp)
        return length - 0.5 * accel * max(0.0, duration - t) ** 2
    return duration, distance


def fractions(duration, distance, length):
    """Share of the way done at the end of each control step."""
    if duration <= 0.0 or length <= 0.0:
        return np.zeros(0)
    n = max(1, int(math.ceil(duration / DT - 1e-9)))
    out = np.array([distance(duration * (i + 1) / n) / length for i in range(n)])
    out[-1] = 1.0
    return np.clip(out, 0.0, 1.0)


def speed_cap(room):
    """Share of the arm's speeds a motion keeps where its plan leaves the elbow room (rad)."""
    share = (room - SLOWEST_ROOM) / (SLOW_ROOM - SLOWEST_ROOM)
    return float(SLOWEST + (1.0 - SLOWEST) * np.clip(share, 0.0, 1.0))


def capped_fractions(length, speed, accel, caps):
    """Share of the way done at the end of each control step, rest to rest at most accel, and at most
    speed * caps[k] at share k / (len(caps) - 1) of the way. None when no cap is below 1."""
    caps = np.asarray(caps, float)
    if length <= 0.0 or caps.size < 2 or float(caps.min()) >= 1.0:
        return None
    dx = length / (caps.size - 1)
    v = speed * np.clip(caps, 1e-3, 1.0)
    v[0] = 0.0
    for k in range(1, v.size):
        v[k] = min(v[k], math.sqrt(v[k - 1] ** 2 + 2.0 * accel * dx))
    v[-1] = 0.0
    for k in range(v.size - 2, -1, -1):
        v[k] = min(v[k], math.sqrt(v[k + 1] ** 2 + 2.0 * accel * dx))
    t = np.concatenate([[0.0], np.cumsum(2.0 * dx / (v[:-1] + v[1:]))])
    duration = float(t[-1])
    n = max(1, int(math.ceil(duration / DT - 1e-9)))
    out = np.empty(n)
    for i in range(n):
        now = duration * (i + 1) / n
        k = int(np.clip(np.searchsorted(t, now, side='right') - 1, 0, v.size - 2))
        tau = now - t[k]
        a = (v[k + 1] ** 2 - v[k] ** 2) / (2.0 * dx)
        out[i] = (k * dx + v[k] * tau + 0.5 * a * tau * tau) / length
    out[-1] = 1.0
    return np.clip(out, 0.0, 1.0)


def _shares(length, pose_at, room, speed=ARM_SPEED):
    """Share of the way done at the end of each step: the trapezoid at speed (m/s, MIN_SPEED to ARM_SPEED; the
    acceleration in proportion), slowed where the way from there to SLOW_AHEAD on leaves the elbow little room."""
    speed = float(np.clip(speed, MIN_SPEED, ARM_SPEED))
    accel = ARM_ACCEL * speed / ARM_SPEED
    if room is not None and length > 0.0:
        rooms = np.array([room(pose_at(float(s))) for s in np.linspace(0.0, 1.0, ROOM_SAMPLES + 1)])
        reach = int(math.ceil(SLOW_AHEAD / (length / ROOM_SAMPLES) - 1e-9))
        ahead = np.array([rooms[k:k + reach + 1].min() for k in range(rooms.size)])
        caps = np.array([speed_cap(float(r)) for r in ahead])
        out = capped_fractions(length, speed, accel * float(caps.min()), caps)
        if out is not None:
            return out
    duration, distance = trapezoid(length, speed, accel)
    return fractions(duration, distance, length)


def path_through(start, poses, room=None, speed=ARM_SPEED):
    """Poses (4x4) at the end of each step from start through poses: each leg a straight line while turning about
    one axis, the whole way rest to rest at most speed (m/s; the turning slowed in proportion), slower where the
    way ahead leaves the elbow little room. One pose is HexaShell's hand_path."""
    knots = [np.asarray(start, float), *(np.asarray(pose, float) for pose in poses)]
    turns = [rotvec(b[:3, :3] @ a[:3, :3].T) for a, b in zip(knots, knots[1:])]
    legs = [max(float(np.linalg.norm(b[:3, 3] - a[:3, 3])), float(np.linalg.norm(turn)) * ARM_SPEED / ARM_TURN)
            for a, b, turn in zip(knots, knots[1:], turns)]
    done = np.concatenate([[0.0], np.cumsum(legs)])
    length = float(done[-1])
    if length <= 0.0:
        return []

    def pose_at(f):
        way = f * length
        i = int(np.clip(np.searchsorted(done, way, side='right') - 1, 0, len(legs) - 1))
        while legs[i] <= 0.0 and i + 1 < len(legs):
            i += 1
        s = 1.0 if legs[i] <= 0.0 else float(np.clip((way - done[i]) / legs[i], 0.0, 1.0))
        a, b = knots[i], knots[i + 1]
        pose = np.eye(4)
        pose[:3, 3] = a[:3, 3] + s * (b[:3, 3] - a[:3, 3])
        pose[:3, :3] = rotation(s * turns[i]) @ a[:3, :3]
        return pose
    return [pose_at(float(f)) for f in _shares(length, pose_at, room, speed)]


def fit_circle(points, prior, pull=FIT_PULL, noise=0.001, iterations=10):
    """Centre (2-D) and radius of the circle through points [n, 2] (sigma noise), the centre pulled toward prior
    (sigma pull): a short arc of track alone does not fix it."""
    pts = np.asarray(points, float)
    centre = np.asarray(prior, float).copy()
    radius = float(np.mean(np.linalg.norm(pts - centre, axis=1)))
    w = noise / pull
    n = len(pts)
    for _ in range(iterations):
        d = pts - centre
        dist = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
        jac = np.zeros((n + 2, 3))
        jac[:n, :2] = -d / dist[:, None]
        jac[:n, 2] = -1.0
        jac[n:, :2] = w * np.eye(2)
        res = np.concatenate([dist - radius, w * (centre - prior)])
        step = np.linalg.lstsq(jac, -res, rcond=None)[0]
        centre, radius = centre + step[:2], radius + float(step[2])
    return centre, radius


# -- the elbow -----------------------------------------------------------------------------------------------
class Elbow:
    """How straight the Panda's elbow is, from the model's geometry.

    The distance from the shoulder (joint 2's anchor) to the wrist (joint 6's anchor) depends on the elbow's angle
    (joint 4) alone and peaks where the arm is straight (straight, well inside the joint's travel: beyond it the
    elbow bends backwards). With the grip site at a pose, joint 7's axis is fixed and the wrist can be anywhere on
    a circle about it, so the distance lies between two bounds (spread). The controller keeps the wrist near the
    nearest of them: the elbow about as bent as the hand's pose allows (room)."""

    def __init__(self, model, data, qadr, limits, link0, site, samples=721):
        scratch = mj.MjData(model)
        scratch.qpos[:] = data.qpos
        ids = [int(np.flatnonzero(model.jnt_qposadr == a)[0]) for a in qadr]
        shoulder, wrist, last = ids[SHOULDER_J], ids[WRIST_J], ids[LAST_J]
        self.wrist_id = wrist
        mj.mj_kinematics(model, scratch)
        link0_r = scratch.xmat[link0].reshape(3, 3)
        #: the shoulder in arm/base
        self.shoulder = link0_r.T @ (scratch.xanchor[shoulder] - scratch.xpos[link0])
        # in the grip site's frame: joint 7's axis, and the circle of the wrist about it
        site_r, site_p = scratch.site_xmat[site].reshape(3, 3), scratch.site_xpos[site]
        axis = site_r.T @ scratch.xaxis[last]
        self.axis = axis / np.linalg.norm(axis)
        on_axis = site_r.T @ (scratch.xanchor[last] - site_p)
        w = site_r.T @ (scratch.xanchor[wrist] - site_p)
        self.center = on_axis + float((w - on_axis) @ self.axis) * self.axis
        self.radius = float(np.linalg.norm(w - self.center))
        # the shoulder-wrist distance against the elbow's angle
        low, high = limits[ELBOW_J]
        grid = np.linspace(low, high, samples)
        dist = np.zeros(samples)
        for k, v in enumerate(grid):
            scratch.qpos[qadr[ELBOW_J]] = v
            mj.mj_kinematics(model, scratch)
            dist[k] = np.linalg.norm(scratch.xanchor[wrist] - scratch.xanchor[shoulder])
        top = int(np.argmax(dist))
        #: the elbow's angle (rad) where the arm is straight, and the shoulder-wrist distance there
        self.straight, self.longest = float(grid[top]), float(dist[top])
        self._grid, self._dist = grid[:top + 1], np.maximum.accumulate(dist[:top + 1])

    def spread(self, site):
        """Nearest and farthest the wrist can be from the shoulder with the grip site at site (arm/base)."""
        v = site[:3, :3].T @ (self.shoulder - site[:3, 3]) - self.center
        along = float(v @ self.axis)
        across = float(np.linalg.norm(v - along * self.axis))
        return math.hypot(along, across - self.radius), math.hypot(along, across + self.radius)

    def angle(self, distance):
        """The elbow's angle (rad) bent so that the shoulder and the wrist are distance apart."""
        return float(np.interp(distance, self._dist, self._grid))

    def room(self, site):
        """The most (rad) the elbow can be bent short of straight with the grip site at site (arm/base)."""
        return self.straight - self.angle(self.spread(site)[0])

    def margin(self, bend):
        """How much nearer (m) the wrist is to the shoulder than with the arm straight, the elbow bent bend (rad)
        short of straight, either way."""
        return self.longest - float(np.interp(self.straight - abs(bend), self._grid, self._dist))


# -- the arm -------------------------------------------------------------------------------------------------
class Arm:
    """The arm of one episode: what it commands OSC_POSE each step, for its goal or its hold. sim is the backend."""

    def __init__(self, sim):
        self.sim = sim
        model, data = sim.model, sim.data
        osc = self.osc = sim.robot.part_controllers['right']
        if osc.name != 'OSC_POSE' or osc.input_type != 'delta':
            raise RuntimeError(f'unexpected arm controller: {osc.name} {osc.input_type}')
        self.scale = np.abs(osc.output_max - osc.output_min) / np.abs(osc.input_max - osc.input_min)
        self.out_mid = (osc.output_max + osc.output_min) / 2.0
        self.in_mid = (osc.input_max + osc.input_min) / 2.0
        self.site = model.site(osc.ref_name).id
        self.link0 = model.body(sim.arm_base).id
        joints = list(osc.joint_index)
        self.qadr = np.array([int(model.jnt_qposadr[j]) for j in joints])
        self.dadr = np.array([int(model.jnt_dofadr[j]) for j in joints])
        self.limits = np.array(model.jnt_range[joints], float)
        self.motors, self.torque_max = [], []
        for j in joints:
            found = np.flatnonzero((model.actuator_trntype == 0) & (model.actuator_trnid[:, 0] == j))
            if not len(found):
                raise RuntimeError(f'no motor drives the joint {model.joint(int(j)).name}')
            self.motors.append(int(found[0]))
            self.torque_max.append(float(np.max(np.abs(model.actuator_ctrlrange[found[0]]))))
        self.motors, self.torque_max = np.array(self.motors), np.array(self.torque_max)
        self.elbow = Elbow(model, data, self.qadr, self.limits, self.link0, self.site)
        self.integral = np.zeros(6)
        self.came_from = self.joints()  # the joints where the last motion started: a stretched hold's way back
        self.hold = self.site_now()  # the grip site pose to hold, arm/base
        self.margin = self.elbow.margin(self.bend())
        self.routine = None  # the generator of a goal or of a give-way, and the command it yielded
        self.pending = None
        self.gave_way = None  # why a hold gave way since it was last asked: 'strained' or 'stretched'

    # -- readings --------------------------------------------------------------------------------------------
    def site_now(self):
        """The grip site in arm/base."""
        d = self.sim.data
        link0, site = np.eye(4), np.eye(4)
        link0[:3, :3], link0[:3, 3] = d.xmat[self.link0].reshape(3, 3), d.xpos[self.link0]
        site[:3, :3], site[:3, 3] = d.site_xmat[self.site].reshape(3, 3), d.site_xpos[self.site]
        return np.linalg.inv(link0) @ site

    def joints(self):
        return self.sim.data.qpos[self.qadr].copy()

    def torques(self):
        """The arm's motor torques (N m)."""
        return self.sim.data.ctrl[self.motors].copy()

    def velocity(self):
        """Linear and angular velocity of the grip site relative to arm/base, in its frame."""
        m, d = self.sim.model, self.sim.data
        site, body = np.zeros(6), np.zeros(6)
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_SITE, self.site, site, 0)
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, self.link0, body, 0)
        rot = d.xmat[self.link0].reshape(3, 3)
        arm = d.site_xpos[self.site] - d.xpos[self.link0]
        linear = site[3:] - body[3:] - np.cross(body[:3], arm)
        return rot.T @ linear, rot.T @ (site[:3] - body[:3])

    def bend(self):
        """How far (rad) the elbow is bent short of straight (negative: bent backwards past it)."""
        return self.elbow.straight - float(self.joints()[ELBOW_J])

    def straining(self):
        """A motor of the arm at its torque limit (STRAIN) with the elbow bent less than STRAIN_BEND."""
        torque = np.abs(self.torques()) / self.torque_max
        return bool(torque.max() >= STRAIN) and self.bend() < STRAIN_BEND

    def joints_still(self):
        return bool(np.all(np.abs(self.sim.data.qvel[self.dadr]) < REST[1]))

    def _stretching(self):
        """Whether the elbow straightens too far: within STRETCH_STOP of straight, or within it STRETCH_AHEAD from
        now at the last step's speed, the wrist moving out; never once the elbow is past straight."""
        bend = self.bend()
        margin = self.elbow.margin(bend)
        out = (self.margin - margin) / DT
        return bend > 0.0 and out > 0.0 and margin - STRETCH_AHEAD * out < self.elbow.margin(STRETCH_STOP)

    def _lag(self, target):
        now = self.site_now()
        return float(np.linalg.norm(target[:3, 3] - now[:3, 3])), turn_between(now[:3, :3], target[:3, :3])

    # -- one step --------------------------------------------------------------------------------------------
    def arm_command(self, previous, target, following):
        """The OSC input for a step whose planned end pose is target (arm/base; previous and following: the
        planned poses a step before and after)."""
        osc = self.osc
        now = self.site_now()
        kp, kd = float(osc.kp[0]), float(osc.kd[0])
        kp_r, kd_r = float(osc.kp[3]), float(osc.kd[3])
        vel = (following[:3, 3] - previous[:3, 3]) / (2.0 * DT)
        acc = (following[:3, 3] - 2.0 * target[:3, 3] + previous[:3, 3]) / DT ** 2
        w_in = rotvec(target[:3, :3] @ previous[:3, :3].T) / DT
        w_out = rotvec(following[:3, :3] @ target[:3, :3].T) / DT
        spin, spin_acc = 0.5 * (w_in + w_out), (w_out - w_in) / DT
        error = np.concatenate([target[:3, 3] - now[:3, 3], rotvec(target[:3, :3] @ now[:3, :3].T)])
        linear, angular = self.velocity()
        still_plan = float(np.linalg.norm(vel)) < 1e-9 and float(np.linalg.norm(spin)) < 1e-9
        if still_plan and float(np.linalg.norm(linear)) < REST[0] and float(np.linalg.norm(angular)) < REST[1]:
            for part, zone, cap in ((slice(0, 3), I_ZONE[0], I_MAX[0]), (slice(3, 6), I_ZONE[1], I_MAX[1])):
                if float(np.linalg.norm(error[part])) < zone:
                    self.integral[part] = _clip_norm(self.integral[part] + KI * error[part], cap)
        goal_p = target[:3, 3] + FEEDFORWARD * (kd * vel + acc) / kp + self.integral[:3] - DAMP * (linear - vel)
        goal_r = rotation(FEEDFORWARD * (kd_r * spin + spin_acc) / kp_r + self.integral[3:]
                          - DAMP * (angular - spin)) @ target[:3, :3]
        # OSC takes its deltas in the frame of its origin site, whose orientation it keeps in MuJoCo's world frame.
        link0_world = self.sim.data.xmat[self.link0].reshape(3, 3)
        to_origin = np.asarray(osc.origin_ori, float).T @ link0_world
        delta = np.concatenate([to_origin @ (goal_p - now[:3, 3]), to_origin @ rotvec(goal_r @ now[:3, :3].T)])
        return np.clip((delta - self.out_mid) / self.scale + self.in_mid, osc.input_min, osc.input_max)

    def command(self):
        """The OSC input of the next step: the goal's or the give-way's, else the hold's."""
        if self.routine is not None:
            return self.pending
        return self.arm_command(self.hold, self.hold, self.hold)

    def run(self, routine):
        """Start a goal's generator in place of whatever runs: the result it returned at once, or None."""
        self.routine = routine
        return self._resume()

    def _resume(self):
        try:
            self.pending = next(self.routine)
        except StopIteration as stop:
            self.routine = self.pending = None
            return stop.value or {}
        return None

    def stepped(self):
        """After a step: the result of the goal that ended with it, or None. A hold that strains or stretches
        gives way, in place of holding on."""
        strained = self.routine is None and self.straining()
        stretched = self.routine is None and not strained and self._stretching()
        if self.routine is not None:
            result = self._resume()
        else:
            result = None
            if strained or stretched:
                self.gave_way = 'strained' if strained else 'stretched'
                self.run(self.give_way(None if strained else self.came_from))
        self.margin = self.elbow.margin(self.bend())
        return result

    def stop(self):
        """End whatever runs and hold where the hand is."""
        self.routine = self.pending = None
        self.hold = self.site_now()
        self.integral[:] = 0.0

    # -- motions: generators that yield the OSC input of each step and return their result ---------------------
    def joint_path(self, goal_joints, samples=64, speed=1.0):
        """Grip-site poses (arm/base) at the end of each step while the arm's joints go in a straight line from
        where they are to goal_joints, rest to rest at speed times the hand's speeds."""
        m = self.sim.model
        scratch = mj.MjData(m)
        scratch.qpos[:] = self.sim.data.qpos
        q0 = scratch.qpos[self.qadr].copy()
        q1 = np.clip(np.asarray(goal_joints, float), self.limits[:, 0], self.limits[:, 1])

        def pose_at(s):
            scratch.qpos[self.qadr] = q0 + s * (q1 - q0)
            mj.mj_kinematics(m, scratch)
            link0, site = np.eye(4), np.eye(4)
            link0[:3, :3], link0[:3, 3] = scratch.xmat[self.link0].reshape(3, 3), scratch.xpos[self.link0]
            site[:3, :3], site[:3, 3] = scratch.site_xmat[self.site].reshape(3, 3), scratch.site_xpos[self.site]
            return np.linalg.inv(link0) @ site
        s = np.linspace(0.0, 1.0, samples + 1)
        coarse = [pose_at(float(v)) for v in s]
        legs = [max(float(np.linalg.norm(b[:3, 3] - a[:3, 3])),
                    turn_between(a[:3, :3], b[:3, :3]) * ARM_SPEED / ARM_TURN) for a, b in zip(coarse, coarse[1:])]
        done = np.concatenate([[0.0], np.cumsum(legs)])
        length = float(done[-1])
        duration, distance = trapezoid(length, speed * ARM_SPEED, speed * ARM_ACCEL)
        poses = []
        for f in fractions(duration, distance, length):
            i = int(np.clip(np.searchsorted(done, f * length), 1, samples))
            w = (f * length - done[i - 1]) / max(1e-12, done[i] - done[i - 1])
            poses.append(pose_at(float(s[i - 1] + w * (s[i] - s[i - 1]))))
        return poses

    def give_way(self, back=None):
        """With back (the joints where the motion started), go back along the joints' line toward them until the
        elbow is GIVE_WAY_BEND more bent, or all the way; without it, or when that would bend the elbow less than
        GIVE_WAY_MIN, pull the hand GIVE_WAY_M straight toward the shoulder (its turn kept). Then hold there until
        the joints rest (GIVE_WAY_STEPS at most). Returns {gave_way_steps, gave_way_m}."""
        self.integral[:] = 0.0
        now = self.site_now()
        gain = None if back is None else (self.elbow.straight - float(back[ELBOW_J])) - self.bend()
        if gain is not None and gain >= GIVE_WAY_MIN:
            q = self.joints()
            path = self.joint_path(q + min(1.0, GIVE_WAY_BEND / gain) * (np.asarray(back, float) - q),
                                   speed=GIVE_WAY_SPEED)
        else:
            toward = self.elbow.shoulder - now[:3, 3]
            pulled = now.copy()
            pulled[:3, 3] += GIVE_WAY_M * toward / max(1e-9, float(np.linalg.norm(toward)))
            path = path_through(now, [pulled])
        goal = path[-1] if path else now
        steps = 0
        for i, pose in enumerate(path):
            before = path[i - 1] if i > 0 else now
            after = path[i + 1] if i + 1 < len(path) else pose
            yield self.arm_command(before, pose, after)
            steps += 1
        for _ in range(GIVE_WAY_STEPS):
            if self.joints_still():
                break
            yield self.arm_command(goal, goal, goal)
            steps += 1
        self.integral[:] = 0.0
        self.hold = self.site_now()
        return {'gave_way_steps': steps, 'gave_way_m': float(np.linalg.norm(self.hold[:3, 3] - now[:3, 3]))}

    def follow(self, path, start):
        """Run a plan of grip-site poses (arm/base, one per step from start), then settle at its last pose. A
        strain or a straightening elbow stops it, and the arm gives way."""
        goal_site = path[-1] if path else start
        self.came_from = self.joints()
        self.integral[:] = 0.0
        steps, behind, blocked, stretched, jammed = 0, 0, False, False, False
        for i, pose in enumerate(path):
            before = path[i - 1] if i > 0 else start
            after = path[i + 1] if i + 1 < len(path) else pose
            yield self.arm_command(before, pose, after)
            steps += 1
            if self.straining():
                jammed = True
                break
            if self._stretching():
                stretched = True
                break
            lag_m, lag_r = self._lag(pose)
            if lag_m > VERY_FAR[0] or lag_r > VERY_FAR[1] or self._not_keeping_up(lag_m, lag_r, before, after):
                behind += 1
            else:
                behind = 0
            if behind >= BLOCKED_STEPS:
                blocked = True
                break
        stalled = False
        if not blocked and not stretched and not jammed:
            scores, far_before = [], None
            for _ in range(SETTLE_STEPS):
                lag_m, lag_r = self._lag(goal_site)
                if lag_m < ARRIVED[0] and lag_r < ARRIVED[1]:
                    break
                # still far from the goal after the plan and not closing in (something holds the hand back)
                far = lag_m / FAR_BEHIND[0] + lag_r / FAR_BEHIND[1]
                if (lag_m > FAR_BEHIND[0] or lag_r > FAR_BEHIND[1]) \
                        and not (far_before is not None and far < CLOSING * far_before):
                    behind += 1
                    if behind >= BLOCKED_STEPS:
                        blocked = True
                        break
                else:
                    behind = 0
                far_before = far
                # the lag in units of the settle tolerance; no longer shrinking: stop waiting
                scores.append(lag_m / ARRIVED[0] + lag_r / ARRIVED[1])
                if len(scores) > STALL_STEPS and scores[-1] > STALL_SHARE * scores[-1 - STALL_STEPS]:
                    stalled = True
                    break
                yield self.arm_command(goal_site, goal_site, goal_site)
                steps += 1
                if self.straining():
                    jammed = True
                    break
                if self._stretching():
                    stretched = True
                    break
        gave = {}
        if jammed or stretched:
            gave = yield from self.give_way(None if jammed else self.came_from)
            steps += gave['gave_way_steps']
        err_m, err_r = self._lag(goal_site)
        reached = not blocked and not stretched and not jammed and err_m < ARRIVED[0] and err_r < ARRIVED[1]
        self.hold = goal_site.copy() if reached else self.site_now()
        if not reached:
            self.integral[:] = 0.0
        reason = ('strained' if jammed else 'stretched' if stretched else 'blocked' if blocked else
                  'reached' if reached else 'short')
        return {'stop_reason': reason, 'steps': steps, 'position_error_m': err_m, 'orientation_error_rad': err_r,
                'stalled': stalled and not reached, **self._after(gave)}

    def _after(self, gave):
        return {'elbow_bend_rad': self.bend(), 'gave_way_m': float(gave.get('gave_way_m', 0.0))}

    def _not_keeping_up(self, lag_m, lag_r, before, after):
        """Behind the plan and not catching up: the hand's speed along the planned direction (of travel, of
        turning) is below KEEP_UP of the plan's."""
        move = after[:3, 3] - before[:3, 3]
        turn = rotvec(after[:3, :3] @ before[:3, :3].T)
        want_v = float(np.linalg.norm(move)) / (2.0 * DT)
        want_w = float(np.linalg.norm(turn)) / (2.0 * DT)
        v, w = self.velocity()
        slow_v = want_v < 1e-6 or float(v @ move) / (2.0 * DT * want_v) < KEEP_UP * want_v
        slow_w = want_w < 1e-6 or float(w @ turn) / (2.0 * DT * want_w) < KEEP_UP * want_w
        return (lag_m > BEHIND[0] and slow_v) or (lag_r > BEHIND[1] and slow_w)

    def push(self, center, axis, angle, push, press, tilt):
        """Push the hinged part the hand touches around the line through center along axis (arm/base) by up to
        angle (rad; its sign the way round). First the hand goes along push until it touches; then each cycle's
        goal lies press past the grip site along push leaned tilt (rad) toward the way the part turns there,
        turned by the part's angle so far, the hand turned with it. The angle comes from the grip site's track
        about the line. A strain or a stretched elbow stops it; the arm then holds where the hand is."""
        a = np.asarray(axis, float) / float(np.linalg.norm(axis))
        u = np.asarray(push, float) / float(np.linalg.norm(push))
        c = np.asarray(center, float)
        way, end = (1.0 if angle >= 0.0 else -1.0), abs(float(angle))
        self.came_from = self.joints()
        self.integral[:] = 0.0
        turn0 = self.site_now()[:3, :3].copy()
        state = {'steps': 0, 'stretched': False, 'jammed': False}

        def run(goal):
            """PRESS_CHUNK steps holding goal; False once a strain or a stretched elbow stops them."""
            for _ in range(PRESS_CHUNK):
                yield self.arm_command(goal, goal, goal)
                state['steps'] += 1
                if self.straining():
                    state['jammed'] = True
                    return False
                if self._stretching():
                    state['stretched'] = True
                    return False
            return True

        touched, touch_m, k, short = False, 0.0, 0, 0
        while touch_m < TOUCH_MAX and k < 2 * TOUCH_MAX / TOUCH_STEP:
            now = self.site_now()
            goal = now.copy()
            goal[:3, :3] = turn0
            goal[:3, 3] = now[:3, 3] + TOUCH_STEP * u
            if not (yield from run(goal)):
                break
            moved = float((self.site_now()[:3, 3] - now[:3, 3]) @ u)
            touch_m += max(0.0, moved)
            k += 1
            short = short + 1 if k > 1 and moved < TOUCH_MOVED else 0  # the first cycle starts from rest
            if short >= 2:
                touched = True
                break
        now = self.site_now()
        radial = now[:3, 3] - c
        e1 = radial - a * float(radial @ a)
        e1 = e1 / max(float(np.linalg.norm(e1)), 1e-9)
        e2 = np.cross(a, e1)

        def plane(p):
            q = p - c
            return np.array([float(q @ e1), float(q @ e2)])
        # the press leans from the push toward the way the part turns where the hand met it
        ahead = way * np.cross(a, e1)
        ahead = ahead - u * float(ahead @ u)
        if float(np.linalg.norm(ahead)) > 1e-6:
            u = math.cos(tilt) * u + math.sin(tilt) * ahead / float(np.linalg.norm(ahead))
        track, hinge, contact = [plane(now[:3, 3])], np.zeros(2), now[:3, 3].copy()
        th = best = hand = 0.0
        best_at = raised_at = cycles = 0
        history, drift = [], 0.0
        stop = None if touched else 'no_touch'
        while stop is None and not state['jammed'] and not state['stretched']:
            if cycles >= PRESS_CYCLES:
                stop = 'cycles'
                break
            now = self.site_now()
            q = plane(now[:3, 3])
            if float(np.linalg.norm(q - track[-1])) > TRACK_STEP:
                track.append(q)
            if len(track) >= 3:
                fit, radius = fit_circle(track, np.zeros(2))
                if float(np.linalg.norm(fit)) < FIT_SHIFT and radius > FIT_RADIUS:
                    hinge = fit
            v0, v1 = track[0] - hinge, q - hinge
            est = way * float(np.angle(np.exp(1j * (math.atan2(v1[1], v1[0]) - math.atan2(v0[1], v0[0])))))
            th = max(th - PRESS_BACK, min(max(est, 0.0), end + PRESS_BACK, th + PRESS_FOLLOW))
            history.append(th)
            drift = float(np.linalg.norm(v1)) - float(np.linalg.norm(v0))
            if abs(drift) > SLID_M:
                stop = 'slid'
                break
            if th > best + PRESS_GAIN:
                best, best_at = th, cycles
            if th >= end:
                stop = 'angle'
                break
            if len(history) > 4 and history[-1] - history[-5] < PRESS_SLOW and press < PRESS_RANGE[1] \
                    and cycles - raised_at >= 4:
                press, raised_at = min(PRESS_RANGE[1], press + PRESS_GROW), cycles
            if cycles - best_at >= PRESS_STALL and press >= PRESS_RANGE[1]:
                stop = 'stalled'
                break
            # the hand turns with the part, unless it lags the turn it was last asked for
            if turn_between(now[:3, :3], rotation(a * way * hand) @ turn0) < TURN_LAG:
                hand = th
            goal = np.eye(4)
            goal[:3, :3] = rotation(a * way * hand) @ turn0
            goal[:3, 3] = now[:3, 3] + press * (rotation(a * way * th) @ u)
            # in the plane the part turns in, through where the hand met it
            goal[:3, 3] += a * float((contact - goal[:3, 3]) @ a)
            cycles += 1
            if not (yield from run(goal)):
                break
        gave = {}
        if state['jammed'] or state['stretched']:
            stop = 'strained' if state['jammed'] else 'stretched'
            gave = yield from self.give_way(None if state['jammed'] else self.came_from)
            state['steps'] += gave['gave_way_steps']
        self.hold = self.site_now()
        self.integral[:] = 0.0
        return {'stop_reason': stop or 'no_touch', 'steps': state['steps'], 'angle_rad': way * th,
                'touched': touched, 'touch_m': touch_m, 'press_m': press, 'hinge_shift_m': float(np.linalg.norm(hinge)),
                'drift_m': drift, 'hand_angle_rad': way * hand, **self._after(gave)}


# -- the base ------------------------------------------------------------------------------------------------
class Base:
    """Kinematics of the base joints in base/odom and the inverse of the base's velocity controller, whose input
    the backend steps."""

    def __init__(self, sim):
        self.sim = sim
        m, d = sim.model, sim.data
        self.controller = controller = sim.robot.part_controllers['base']
        ids = [m.joint(name).id for name in BASE_JOINTS]
        self.qpos = np.array([m.jnt_qposadr[j] for j in ids])
        if not np.allclose(m.jnt_axis[ids[2]], (0.0, 0.0, 1.0)):
            raise RuntimeError(f'unexpected base yaw axis {m.jnt_axis[ids[2]]}')
        self.axes = np.array([m.jnt_axis[j][:2] for j in ids[:2]], float).T
        self.pivot = np.array(m.jnt_pos[ids[2]][:2], float)
        body = int(m.jnt_bodyid[ids[0]])
        parent = int(m.body_parentid[body])
        world = np.eye(4)
        world[:3, :3], world[:3, 3] = d.xmat[parent].reshape(3, 3), d.xpos[parent]
        local = np.eye(4)
        local[:3, :3] = Rotation.from_quat(m.body_quat[body], scalar_first=True).as_matrix()
        local[:3, 3] = m.body_pos[body]
        self.frame = sim.to_odom() @ world @ local  # where the joints act, in base/odom (fixed)
        self.heading0 = math.atan2(self.frame[1, 0], self.frame[0, 0])
        actuators = [next(a for a in range(m.nu) if int(m.actuator_trnid[a, 0]) == j) for j in ids]
        kv = np.array([m.actuator_gainprm[a, 0] for a in actuators], float)
        dof = np.array([m.jnt_dofadr[j] for j in ids])
        self.friction = np.array([m.dof_frictionloss[k] for k in dof], float) / kv
        self.low = np.asarray(controller.actuator_min, float)
        self.high = np.asarray(controller.actuator_max, float)
        self.mid, self.half = 0.5 * (self.high + self.low), 0.5 * (self.high - self.low)
        kind = type(controller).__name__
        if kind == 'LegacyMobileBaseJointVelocityController':
            if controller._check_forward_joint_reversed():
                raise RuntimeError('base forward joint along y: not supported')
            self.sense = 1.0  # joint velocity = R(theta) action
        elif kind == 'MobileBaseJointVelocityController':
            self.sense = -1.0  # joint velocity = R(-theta) action
        else:
            raise RuntimeError(f'unsupported base controller {kind}')

    def joints(self):
        return self.sim.data.qpos[self.qpos].copy()

    def pose(self, q=None):
        """(x, y, heading) of the base origin in base/odom, the heading continuous."""
        q = self.joints() if q is None else np.asarray(q, float)
        local = self.axes @ q[:2] + self.pivot - _rot2(q[2]) @ self.pivot
        p = self.frame @ np.array([local[0], local[1], 0.0, 1.0])
        return np.array([p[0], p[1], q[2] + self.heading0])

    def inverse(self, pose):
        x, y, heading = (float(v) for v in pose)
        q_yaw = heading - self.heading0
        local = np.linalg.inv(self.frame) @ np.array([x, y, 0.0, 1.0])
        slides = np.linalg.solve(self.axes, local[:2] - self.pivot + _rot2(q_yaw) @ self.pivot)
        return np.array([slides[0], slides[1], q_yaw])

    def _theta(self):
        _, ori = self.controller.get_base_pose()
        now = math.atan2(ori[1, 0], ori[0, 0])
        init = np.asarray(self.controller.init_ori, float)
        return now - math.atan2(init[1, 0], init[0, 0])

    def action(self, joint_velocity):
        """The base controller's input for joint velocities, the joints' Coulomb friction added back."""
        cmd = np.array(joint_velocity, float)
        moving = np.abs(cmd) > BASE_MIN_SPEED
        cmd[~moving] = 0.0
        cmd[moving] += np.sign(cmd[moving]) * self.friction[moving]
        cmd = np.clip(cmd, self.low, self.high)
        norm = (cmd - self.mid) / self.half
        xy = _rot2(self.sense * self._theta()).T @ norm[:2]
        return np.array([xy[0], xy[1], norm[2]])

    def drive(self, target, about, hand, arm):
        """Drive to target = (x, y, heading), base/odom, straight or, with about = (x, y), turning rigidly about
        that floor point. Yields the controller's input for each step. hand() is the grip site's (x, y) in
        base/odom; arm is the Arm, whose hold giving way stops the drive."""
        start = self.pose()
        target = np.asarray(target, float).copy()
        target[2] = start[2] + (target[2] - start[2] if about is not None else _wrap(target[2] - start[2]))
        turn = abs(float(target[2] - start[2]))
        if about is None:
            move = float(np.hypot(*(target[:2] - start[:2])))
        else:
            # round a point: the farther of the base origin and the hand goes the longest way
            move = turn * max(float(np.hypot(*(start[:2] - about))), float(np.hypot(*(hand() - about))))
        d_move, f_move = trapezoid(move, BASE_SPEED, BASE_ACCEL)
        d_turn, f_turn = trapezoid(turn, BASE_TURN, BASE_TURN_ACCEL)
        shares = fractions(d_move, f_move, move) if d_move >= d_turn else fractions(d_turn, f_turn, turn)
        plan = [self.inverse(_along(start, target, s, about)) for s in shares]
        final, previous = self.inverse(target), self.inverse(start)
        trail, steps, reason, off, off_steps = [start], 0, None, None, 0
        arm.gave_way = None
        for i in range(len(plan) + BASE_SETTLE_STEPS):
            q = self.joints()
            planned = None
            if i < len(plan):
                want = plan[i]
                velocity = (want - previous) / DT + BASE_GAIN * (previous - q)
                previous = want
                planned = self.pose(want)
            else:
                if _within(self.pose(), target):
                    break
                velocity = BASE_SETTLE_GAIN * (final - q)
            yield self.action(velocity)
            steps += 1
            if arm.gave_way:
                # the arm pressed on something or its elbow straightened: driving on would press it harder
                reason = f'arm_{arm.gave_way}'
                break
            pose = self.pose()
            trail.append(pose)
            if planned is not None:
                off = _offset(pose, planned)
                if float(np.hypot(*off[:2])) > BASE_OFF[0] or abs(off[2]) > BASE_OFF[1]:
                    off_steps += 1
                    if off_steps >= BASE_OFF[2]:
                        reason = 'pushed'
                        break
                else:
                    off_steps = 0
            n = BASE_STUCK[2]
            if len(trail) > n and not _within(pose, target):
                moved = float(np.hypot(*(pose[:2] - trail[-1 - n][:2])))
                turned = abs(float(pose[2] - trail[-1 - n][2]))
                if moved < BASE_STUCK[0] and turned < BASE_STUCK[1]:
                    reason = 'blocked'
                    break
        pose = self.pose()
        err_m = float(np.hypot(*(pose[:2] - target[:2])))
        err_r = abs(_wrap(float(pose[2] - target[2])))
        arrived = err_m < BASE_TOL[0] and err_r < BASE_TOL[1]
        result = {'stop_reason': reason or ('reached' if arrived else 'blocked'), 'steps': steps,
                  'pose': [float(pose[0]), float(pose[1]), _wrap(float(pose[2]))],
                  'position_error_m': err_m, 'heading_error_rad': err_r}
        if reason == 'pushed':
            # where the base is relative to where the plan had it: ahead (+), left (+), turned
            result['off_path'] = [float(off[0]), float(off[1]), float(off[2])]
        return result


def _along(start, target, share, about):
    """The pose share of the way from start to target: straight, or round about."""
    if about is None:
        return start + share * (target - start)
    turn = share * float(target[2] - start[2])
    xy = about + _rot2(turn) @ (start[:2] - about)
    return np.array([xy[0], xy[1], start[2] + turn])


def _offset(pose, planned):
    """pose relative to planned (x, y, heading): forward and left in the planned heading, turn."""
    d = _rot2(float(planned[2])).T @ (np.asarray(pose[:2], float) - np.asarray(planned[:2], float))
    return np.array([d[0], d[1], _wrap(float(pose[2] - planned[2]))])


def _within(pose, target):
    return (float(np.hypot(*(np.asarray(pose[:2]) - np.asarray(target[:2])))) < BASE_TOL[0]
            and abs(_wrap(float(pose[2] - target[2]))) < BASE_TOL[1])


# -- the devices' goals ----------------------------------------------------------------------------------------
class Goals:
    """The goals of one episode's devices, as SimulatorBackend's actions report them: start and end between
    steps, commands() before a step and stepped() after it. sim is the backend, which supplies model, data, robot,
    arm_base, to_odom(), tcp_in_site (the grip site's pose in gripper/tcp), finger_width() and finger_speed()."""

    OPERATIONS = ('arm/move', 'arm/push', 'gripper/grasp', 'gripper/release', 'base/drive', 'torso/move')

    def __init__(self, sim):
        self.sim = sim
        self.arm = Arm(sim)
        self.base = Base(sim)
        self.goals = {}  # operation -> its report, as the world reads it
        self.active = {}  # operation -> the generator of a goal that is not the arm's
        self.commands = {}  # group -> what its goal commands it for the next step
        self.arm_operation = None  # the arm's goal that runs
        self.level = float(np.asarray(sim.robot.gripper['right'].current_action).reshape(-1)[-1])
        self.holding, self.hold_gap = False, None
        torso = sim.robot.part_controllers['torso']
        self._torso = int(torso.qpos_index[0]), int(torso.qvel_index[0])
        self.torso_limits = tuple(float(v) for v in sim.model.jnt_range[torso.joint_index[0]])

    # -- readings --------------------------------------------------------------------------------------------
    def tcp_pose(self):
        """The measured pose of gripper/tcp in arm/base, [x, y, z, qx, qy, qz, qw]."""
        return seven(self.arm.site_now() @ np.linalg.inv(self.sim.tcp_in_site))

    def _site(self, pose):
        return matrix(pose) @ self.sim.tcp_in_site

    def hold_flange(self):
        """The flange pose in arm/base at the pose the arm holds."""
        return seven(self.arm.hold @ np.linalg.inv(self.sim.flange_in_site))

    def torso(self):
        return float(self.sim.data.qpos[self._torso[0]])

    def hand_xy(self):
        d = self.sim.data
        return (self.sim.to_odom() @ np.r_[d.site_xpos[self.arm.site], 1.0])[:2]

    # -- lifecycle -------------------------------------------------------------------------------------------
    def start(self, operation, goal):
        device, name = operation.split('/')
        self._drop(operation)
        try:
            if not isinstance(goal, dict):
                raise Refused('a goal is a JSON object')
            routine = getattr(self, f'_{device}_{name}')(goal)
        except Refused as error:  # it commands nothing: the device goes on as it was
            self.goals[operation] = {'status': 'aborted', 'feedback': None, 'commands': {},
                                     'result': {'stop_reason': 'invalid', 'message': str(error)}}
            return
        if device == 'arm':
            if self.arm_operation and self.arm_operation != operation:
                self._drop(self.arm_operation)
            self.arm_operation = operation
            result = self.arm.run(routine)
            if result is not None:
                self._finish(operation, result)
            else:
                self._report(operation)
            return
        self.active[operation] = routine
        self._advance(operation)

    def end(self, operation, reason):
        if operation == self.arm_operation or operation in self.active:
            self._drop(operation)
            self._finish(operation, {'stop_reason': 'ended'}, reason)

    def _drop(self, operation):
        """Stop a goal's generator without a report; its device holds where it is."""
        device = operation.partition('/')[0]
        if operation == self.arm_operation:
            self.arm_operation = None
            self.arm.stop()
        elif self.active.pop(operation, None) is not None:
            if device == 'base':
                self.commands['base'] = np.zeros(3)
            elif device == 'torso':
                self.commands['torso'] = [self.torso()]

    def _held(self, device):
        """What a device is left commanded between goals."""
        if device == 'arm':
            return self.hold_flange()
        if device == 'gripper':
            return [self.level]
        return np.zeros(3) if device == 'base' else self.commands.get('torso', [self.torso()])

    def _report(self, operation, feedback=None):
        device = operation.partition('/')[0]
        self.goals[operation] = {'status': None, 'result': None, 'feedback': feedback or self._feedback(device),
                                 'commands': {device: self._held(device) if device in ('arm', 'gripper')
                                              else self.commands[device]}}

    def _feedback(self, device):
        if device == 'arm':
            return {'pose': [float(v) for v in self.tcp_pose()], 'elbow_bend_rad': self.arm.bend()}
        if device == 'gripper':
            return {'width_m': self.sim.finger_width()}
        if device == 'base':
            return {'pose': [float(v) for v in self.sim.state()[0][-3:]]}
        return {'height_m': self.torso()}

    def _finish(self, operation, result, text=None):
        device, name = operation.split('/')
        reason = result['stop_reason']
        done = reason in ('reached', 'angle')
        result = dict(result)
        if device == 'arm':
            result['pose'] = [float(v) for v in self.tcp_pose()]
        result['message'] = text or self._words(operation, result)
        self.goals[operation] = {'status': 'succeeded' if done else 'aborted', 'feedback': None,
                                 'commands': {device: self._held(device)}, 'result': result}

    @staticmethod
    def _words(operation, result):
        device, name = operation.split('/')
        reason = result['stop_reason'].replace('_', ' ')
        steps = f" after {result.get('steps', 0)} steps"
        if operation == 'arm/move':
            return (f"{reason}: {result['position_error_m']:.3f} m and {result['orientation_error_rad']:.3f} rad "
                    f"from the pose{steps}")
        if operation == 'arm/push':
            return f"{reason}: the part turned {result['angle_rad']:.3f} rad{steps}"
        if device == 'gripper':
            return f"{reason}: the fingers are {result['width_m']:.4f} m apart{steps}"
        if device == 'base':
            return (f"{reason}: {result['position_error_m']:.3f} m and {result['heading_error_rad']:.3f} rad from "
                    f"the pose{steps}")
        return f"{reason}: at {result['height_m']:.3f} m{steps}"

    def _advance(self, operation):
        """Resume a goal that is not the arm's: its command for the next step, or its end."""
        device = operation.partition('/')[0]
        try:
            command = next(self.active[operation])
        except StopIteration as stop:
            del self.active[operation]
            if device == 'base':
                self.commands['base'] = np.zeros(3)
            self._finish(operation, stop.value)
            return
        if command is not None:
            self.commands[device] = command
        self._report(operation)

    def stepped(self):
        """After a step: advance every goal, and keep the gripper's hold up to date."""
        result = self.arm.stepped()
        if self.arm_operation:
            if result is not None:
                operation, self.arm_operation = self.arm_operation, None
                self._finish(operation, result)
            else:
                self._report(self.arm_operation)
        for operation in list(self.active):
            self._advance(operation)
        if self.holding and 'gripper/grasp' not in self.active and 'gripper/release' not in self.active:
            empty = HOLD_MIN_M if self.hold_gap is None else self.hold_gap + EASED_EMPTY_M
            if self.sim.finger_width() < empty:
                self.holding, self.hold_gap = False, None  # what the fingers held slipped out

    # -- arm -------------------------------------------------------------------------------------------------
    def _arm_move(self, goal):
        fields(goal, ARM_FIELDS['move'], 'move')
        if ('pose' in goal) == ('poses' in goal):
            raise Refused('a move goal has pose, one pose of gripper/tcp in arm/base, or poses, a list of them')
        poses = [goal['pose']] if 'pose' in goal else goal['poses']
        if not isinstance(poses, list) or not 1 <= len(poses) <= 512:
            raise Refused('poses is a list of 1 to 512 poses')
        sites = [self._site(unit_pose(pose, 'pose')) for pose in poses]
        speed = number(goal, 'speed_m_s', MIN_SPEED, ARM_SPEED, ARM_SPEED)
        start = self.arm.site_now()
        return self.arm.follow(path_through(start, sites, self.arm.elbow.room, speed), start)

    def _arm_push(self, goal):
        fields(goal, ARM_FIELDS['push'], 'push')
        center = vector(goal, 'center', 3)
        axis = vector(goal, 'axis', 3, [0.0, 0.0, 1.0])
        if float(np.linalg.norm(axis)) < 1e-6:
            raise Refused('axis is a direction')
        axis = axis / float(np.linalg.norm(axis))
        angle = number(goal, 'angle_rad', -math.pi, math.pi)
        if angle == 0:
            raise Refused('angle_rad is not 0')
        press = number(goal, 'press_m', *PRESS_RANGE, 0.03)
        tilt = number(goal, 'tilt_rad', 0.0, TILT_MAX, math.radians(25.0))
        arm = self.arm.site_now()[:3, 3] - center
        if goal.get('direction') is None:
            # along the hand's circle about the hinge, the way the angle turns
            direction = np.cross(axis, arm - axis * float(arm @ axis)) * math.copysign(1.0, angle)
            if float(np.linalg.norm(direction)) < 0.02:
                raise Refused('the hand is on the hinge line: center is a point on the hinge, away from the hand')
        else:
            direction = vector(goal, 'direction', 3)
            if float(np.linalg.norm(direction)) < 1e-6:
                raise Refused('direction is a direction')
        return self.arm.push(center, axis, angle, direction, press, tilt)

    # -- gripper ---------------------------------------------------------------------------------------------
    def _gripper_grasp(self, goal):
        fields(goal, (), 'grasp')
        return self._grip(0.0)

    def _gripper_release(self, goal):
        fields(goal, ('opening',), 'release')
        return self._grip(number(goal, 'opening', 0.0, 1.0, 1.0))

    def _grip(self, opening):
        """Move the fingers to an opening (0 closed to 1 open, in steps of GRIP_STEP / 2) and wait until they
        stop. A close that stops on something holds it; a partial close that stops wider than asked holds what is
        between the fingers, and after a hold it is a light hold that keeps what stays wider than its gap."""
        level = 1.0 - 2.0 * opening
        self.level = float(np.clip(round(level / GRIP_STEP) * GRIP_STEP, -1.0, 1.0))
        asked = (1.0 - self.level) / 2.0 * FINGER_STROKE_M
        before, was_holding = self.sim.finger_width(), self.holding
        self.holding, self.hold_gap = False, None
        gripper = self.sim.robot.gripper['right']
        steps = 0
        while steps < GRIP_STEPS_MAX:
            at_goal = abs(float(np.asarray(gripper.current_action).reshape(-1)[-1]) - self.level) < 1e-6
            if at_goal and steps >= 2 and self.sim.finger_speed() < FINGERS_STILL:
                break
            yield [self.level]
            steps += 1
        width = self.sim.finger_width()
        done = abs(float(np.asarray(gripper.current_action).reshape(-1)[-1]) - self.level) < 1e-6
        held_back = False
        if not done:
            holding = False
        elif self.level >= 0.9:
            holding = width > HOLD_MIN_M
        elif was_holding:
            holding = width >= asked + EASED_EMPTY_M
            self.hold_gap = asked if holding else None
        else:
            holding = before > asked + 0.002 and width > asked + 0.005
            held_back = before < asked - 0.002 and width < asked - 0.005
            self.hold_gap = asked if holding else None
        self.holding = bool(holding)
        return {'stop_reason': 'reached' if done else 'late', 'steps': steps, 'width_m': width,
                'opening': (1.0 - self.level) / 2.0, 'holding': self.holding, 'held_back': held_back}

    # -- base ------------------------------------------------------------------------------------------------
    def _base_drive(self, goal):
        fields(goal, ('pose', 'about', 'turn_rad'), 'drive')
        now = self.base.pose()
        if 'about' in goal:
            if 'pose' in goal:
                raise Refused('a drive goal has pose, or about with turn_rad')
            about = vector(goal, 'about', 2)
            turn = number(goal, 'turn_rad', -math.pi, math.pi)
            if turn == 0:
                raise Refused('turn_rad is not 0')
            xy = about + _rot2(turn) @ (now[:2] - about)
            target = np.array([xy[0], xy[1], now[2] + turn])
        else:
            if 'turn_rad' in goal or 'pose' not in goal:
                raise Refused('a drive goal has pose, or about with turn_rad')
            about, target = None, vector(goal, 'pose', 3)
        if float(np.hypot(*(target[:2] - now[:2]))) > DRIVE_MAX_M:
            raise Refused(f'a drive goes at most {DRIVE_MAX_M:g} m')
        return self.base.drive(target, about, self.hand_xy, self.arm)

    # -- torso -----------------------------------------------------------------------------------------------
    def _torso_move(self, goal):
        fields(goal, ('height_m', 'speed_m_s'), 'move')
        target = number(goal, 'height_m', *self.torso_limits)
        speed = number(goal, 'speed_m_s', TORSO_MIN_SPEED, TORSO_SPEED, TORSO_SPEED)
        return self._lift(target, speed)

    def _lift(self, target, speed):
        """Move the lift to target (m) with its target at most speed (m/s), until it is there and at rest. The
        arm's hold giving way stops it: the lift carries the arm."""
        start = self.torso()
        duration, distance = trapezoid(abs(target - start), speed, 4.0 * speed)
        shares = fractions(duration, distance, abs(target - start))
        self.arm.gave_way = None
        steps, reason, gaps = 0, None, []
        for i in range(len(shares) + 60):
            if i >= len(shares):
                gap = abs(self.torso() - target)
                if gap < TORSO_TOL and abs(float(self.sim.data.qvel[self._torso[1]])) < REST[0]:
                    reason = 'reached'
                    break
                gaps.append(gap)
                if len(gaps) > TORSO_STALL[1] and gaps[-1 - TORSO_STALL[1]] - gap < TORSO_STALL[0]:
                    reason = 'stalled'
                    break
            yield [start + (target - start) * float(shares[i] if i < len(shares) else 1.0)]
            steps += 1
            if self.arm.gave_way:
                reason = f'arm_{self.arm.gave_way}'
                break
        height = self.torso()
        if reason != 'reached':
            self.commands['torso'] = [height]
        return {'stop_reason': reason or 'stalled', 'steps': steps, 'height_m': height,
                'position_error_m': abs(height - target)}
