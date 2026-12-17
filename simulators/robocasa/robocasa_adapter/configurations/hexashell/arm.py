"""Panda motion, elbow and torque guards, move and push.

Adapted from HexaShell (Apache 2.0), benches/arm.py and benches/robocasa/control.py.
"""
import math

import numpy as np

from kinex_sim.core.actions import Refused
from kinex_sim.manipulation import number, unit_pose

from .motion import (
    _clip_norm,
    fields,
    fit_circle,
    fractions,
    path_through,
    rotation,
    rotvec,
    trapezoid,
    turn_between,
    vector,
)
from .parameters import (
    ARM_ACCEL,
    ARM_FIELDS,
    ARM_SPEED,
    ARM_TURN,
    ARRIVED,
    BEHIND,
    BLOCKED_STEPS,
    CLOSING,
    DAMP,
    DT,
    ELBOW_J,
    FAR_BEHIND,
    FEEDFORWARD,
    FIT_RADIUS,
    FIT_SHIFT,
    GIVE_WAY_BEND,
    GIVE_WAY_M,
    GIVE_WAY_MIN,
    GIVE_WAY_SPEED,
    GIVE_WAY_STEPS,
    I_MAX,
    I_ZONE,
    KEEP_UP,
    KI,
    LAST_J,
    MIN_SPEED,
    PRESS_BACK,
    PRESS_CHUNK,
    PRESS_CYCLES,
    PRESS_FOLLOW,
    PRESS_GAIN,
    PRESS_GROW,
    PRESS_RANGE,
    PRESS_SLOW,
    PRESS_STALL,
    REST,
    SETTLE_STEPS,
    SHOULDER_J,
    SLID_M,
    STALL_SHARE,
    STALL_STEPS,
    STRAIN,
    STRAIN_BEND,
    STRETCH_AHEAD,
    STRETCH_STOP,
    TILT_MAX,
    TOUCH_MAX,
    TOUCH_MOVED,
    TOUCH_STEP,
    TRACK_STEP,
    TURN_LAG,
    VERY_FAR,
    WRIST_J,
)


# -- the elbow -----------------------------------------------------------------------------------------------
class Elbow:
    """How straight the Panda's elbow is, from the model's geometry.

    The distance from the shoulder (joint 2's anchor) to the wrist (joint 6's anchor) depends on the elbow's angle
    (joint 4) alone and peaks where the arm is straight (straight, well inside the joint's travel: beyond it the
    elbow bends backwards). With the grip site at a pose, joint 7's axis is fixed and the wrist can be anywhere on
    a circle about it, so the distance lies between two bounds (spread). The controller keeps the wrist near the
    nearest of them: the elbow about as bent as the hand's pose allows (room)."""

    def __init__(self, model, data, qadr, limits, link0, site, samples=721):
        import mujoco as mj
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
        import mujoco as mj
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
        import mujoco as mj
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


def move(ctrl, goal):
    fields(goal, ARM_FIELDS['move'], 'move')
    if ('pose' in goal) == ('poses' in goal):
        raise Refused('a move goal has pose, one pose of gripper/tcp in arm/base, or poses, a list of them')
    poses = [goal['pose']] if 'pose' in goal else goal['poses']
    if not isinstance(poses, list) or not 1 <= len(poses) <= 512:
        raise Refused('poses is a list of 1 to 512 poses')
    sites = [ctrl._site(unit_pose(pose)) for pose in poses]
    speed = number(goal, 'speed_m_s', MIN_SPEED, ARM_SPEED, ARM_SPEED)
    start = ctrl.arm.site_now()
    return ctrl.arm.follow(path_through(start, sites, ctrl.arm.elbow.room, speed), start)


def push(ctrl, goal):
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
    arm = ctrl.arm.site_now()[:3, 3] - center
    if goal.get('direction') is None:
        # along the hand's circle about the hinge, the way the angle turns
        direction = np.cross(axis, arm - axis * float(arm @ axis)) * math.copysign(1.0, angle)
        if float(np.linalg.norm(direction)) < 0.02:
            raise Refused('the hand is on the hinge line: center is a point on the hinge, away from the hand')
    else:
        direction = vector(goal, 'direction', 3)
        if float(np.linalg.norm(direction)) < 1e-6:
            raise Refused('direction is a direction')
    return ctrl.arm.push(center, axis, angle, direction, press, tilt)
