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

import numpy as np

from kinex_sim.core.actions import ActionExecutor, Refused, finished, running

from ..geometry import FINGERS
from .arm import Arm
from .base import Base
from .motion import matrix, seven
from .parameters import EASED_EMPTY_M, HOLD_MIN_M


class Goals(ActionExecutor):
    """The goals of one episode's devices, as SimulatorBackend's actions report them: start and end between
    steps, apply() before a step and stepped() after it. sim is the backend, which supplies model, data, robot,
    arm_base, to_odom(), tcp_in_site (the grip site's pose in gripper/tcp), finger_width() and finger_speed()."""

    def __init__(self, sim):
        super().__init__(sim)
        self.arm = Arm(sim)
        self.base = Base(sim)
        self.fingers = [(int(sim.model.jnt_qposadr[j]), int(sim.model.jnt_dofadr[j]))
                        for j in (sim.model.joint(name).id for name in FINGERS)]
        self.level = float(np.asarray(sim.robot.gripper['right'].current_action).reshape(-1)[-1])
        self.holding, self.hold_gap = False, None
        torso = sim.robot.part_controllers['torso']
        self._torso = int(torso.qpos_index[0]), int(torso.qvel_index[0])
        self.torso_target = self.torso()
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
    def prepare(self, operation, goal):
        if not isinstance(goal, dict):
            raise Refused('a goal is a JSON object')
        device = operation.partition('/')[0]
        routine = self.sim.control.actions[operation].handler(self, goal)
        self.replace_group(device)
        return routine

    def interrupt(self, operation, routine, reason):
        device = operation.partition('/')[0]
        if device == 'arm':
            self.arm.stop()
        elif device == 'torso':
            self.torso_target = self.torso()
        return self._finish(operation, {'stop_reason': 'ended'}, reason)

    def _held(self, device):
        """What a device is left commanded between goals."""
        if device == 'arm':
            return self.hold_flange()
        if device == 'gripper':
            return [self.level]
        return np.zeros(3) if device == 'base' else [self.torso_target]

    def _feedback(self, device):
        if device == 'arm':
            return {'pose': [float(v) for v in self.tcp_pose()], 'elbow_bend_rad': self.arm.bend()}
        if device == 'gripper':
            return {'width_m': self.sim.finger_width()}
        if device == 'base':
            return {'pose': [float(v) for v in self.sim.state()[0][-3:]]}
        return {'height_m': self.torso()}

    def _finish(self, operation, result, text=None):
        device = operation.partition('/')[0]
        reason = result['stop_reason']
        done = reason in ('reached', 'angle')
        result = dict(result)
        if device == 'arm':
            result['pose'] = [float(v) for v in self.tcp_pose()]
        result['message'] = text or self._words(operation, result)
        return finished(done, {device: self._held(device)}, result)

    @staticmethod
    def _words(operation, result):
        device = operation.partition('/')[0]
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

    def advance(self, operation, routine, **observations):
        device = operation.partition('/')[0]
        if device == 'arm':
            # Admission starts the routine. After physics the arm has already advanced, even on a hold.
            arm_result = observations['arm_result'] if 'arm_result' in observations else self.arm.run(routine)
            if arm_result is not None:
                return self._finish(operation, arm_result)
            command = self.hold_flange()
        else:
            try:
                command = next(routine)
            except StopIteration as stop:
                return self._finish(operation, stop.value)
            if device == 'torso':
                self.torso_target = command[0]
        return running({device: command}, self._feedback(device))

    def stepped(self):
        """Advance the arm first, even between goals: a hold that gives way can stop a drive or lift."""
        super().stepped(arm_result=self.arm.stepped())
        if self.holding and 'gripper/grasp' not in self.active and 'gripper/release' not in self.active:
            empty = HOLD_MIN_M if self.hold_gap is None else self.hold_gap + EASED_EMPTY_M
            if self.sim.finger_width() < empty:
                self.holding, self.hold_gap = False, None  # what the fingers held slipped out
