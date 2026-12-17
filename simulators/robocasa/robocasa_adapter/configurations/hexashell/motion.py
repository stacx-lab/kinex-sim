"""Shared pose, trajectory and action input functions.

Adapted from HexaShell (Apache 2.0), benches/arm.py and benches/robocasa/control.py.
"""
import math

import numpy as np
from scipy.spatial.transform import Rotation

from kinex_sim.core.actions import Refused

from .parameters import (
    ARM_ACCEL,
    ARM_SPEED,
    ARM_TURN,
    DT,
    FIT_PULL,
    MIN_SPEED,
    ROOM_SAMPLES,
    SLOW_AHEAD,
    SLOW_ROOM,
    SLOWEST,
    SLOWEST_ROOM,
)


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


def vector(goal, name, size, default=None):
    value = goal.get(name, default)
    try:
        out = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        out = None
    if out is None or out.shape != (size,) or not np.all(np.isfinite(out)):
        raise Refused(f'{name} is {size} numbers')
    return out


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
