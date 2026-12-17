"""Omron odometry and drive.

Adapted from HexaShell (Apache 2.0), benches/arm.py and benches/robocasa/control.py.
"""
import math

import numpy as np
from scipy.spatial.transform import Rotation

from kinex_sim.core.actions import Refused
from kinex_sim.manipulation import number

from .motion import _rot2, _wrap, fields, fractions, trapezoid, vector
from .parameters import (
    BASE_ACCEL,
    BASE_GAIN,
    BASE_JOINTS,
    BASE_MIN_SPEED,
    BASE_OFF,
    BASE_SETTLE_GAIN,
    BASE_SETTLE_STEPS,
    BASE_SPEED,
    BASE_STUCK,
    BASE_TOL,
    BASE_TURN,
    BASE_TURN_ACCEL,
    DRIVE_MAX_M,
    DT,
)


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


def drive(ctrl, goal):
    fields(goal, ('pose', 'about', 'turn_rad'), 'drive')
    now = ctrl.base.pose()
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
    return ctrl.base.drive(target, about, ctrl.hand_xy, ctrl.arm)
