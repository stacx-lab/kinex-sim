"""Finite ROS-only exercise of the base, torso, arm, gripper and camera endpoints; not a task policy. By default,
the basic configuration, the arm and gripper take joint and grip targets; in the handcrafted configuration they take goals
(move, grasp, release); in the hexashell configuration every actuator takes its own goals."""
import json
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from custom_interfaces.action import Json
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image, JointState, MultiDOFJointState
from std_msgs.msg import Float64
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from kinex_sim.catalog.robots import catalog_profiles
from kinex_sim.clients import WorldClockClient
from kinex_sim.project import project_root
from kinex_sim_runtime.devices import STREAM_QOS

CAMERAS = ('camera_left', 'camera_right', 'camera_wrist')


class ControlDemo(Node):
    def __init__(self):
        super().__init__('robocasa_control_demo')
        self.last, self.image_count = {}, dict.fromkeys(CAMERAS, 0)
        for device in ('arm', 'torso', 'gripper'):
            self.create_subscription(JointState, f'{device}/joint_state',
                                     lambda m, d=device: self.last.update({d: m}), STREAM_QOS)
        self.create_subscription(Odometry, 'base/odometry', lambda m: self.last.update(base=m), STREAM_QOS)
        self.create_subscription(MultiDOFJointState, 'arm/pose_state', lambda m: self.last.update(pose=m), STREAM_QOS)
        for camera in CAMERAS:
            self.create_subscription(Image, f'{camera}/image', lambda m, c=camera: self.on_image(c, m),
                                     qos_profile_sensor_data)
        # The arm and gripper take joint and grip targets, or in the handcrafted configuration goals.
        self.joint_target = {device: self.create_publisher(JointTrajectory, f'{device}/joint_target', 1)
                             for device in ('arm', 'torso')}
        self.gripper_target = self.create_publisher(Float64, 'gripper/target', 1)
        self.goals = {name: ActionClient(self, Json, name) for name in ('arm/move', 'gripper/grasp', 'gripper/release')}
        # In the hexashell configuration the base and the torso take goals too, and no targets.
        self.more = {name: ActionClient(self, Json, name) for name in ('base/drive', 'torso/move')}
        self.velocity = self.create_publisher(Twist, 'base/velocity', 1)
        self.world = WorldClockClient(self)

    def on_image(self, camera, msg):
        if msg.encoding != 'rgb8' or len(msg.data) != msg.width * msg.height * 3:
            raise AssertionError(f'invalid {camera} RGB image')
        self.image_count[camera] += 1

    def wait(self, predicate, timeout=180.):
        deadline = time.monotonic() + timeout
        while rclpy.ok() and time.monotonic() < deadline:
            if predicate():
                return
            rclpy.spin_once(self, timeout_sec=.02)
        raise RuntimeError('timed out waiting for the RoboCasa graph')

    def spin(self, seconds=.1):
        deadline = time.monotonic() + seconds
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=.01)

    def advance(self, seconds):
        # Works in both modes. Stepped admits ticks; realtime observes elapsed sim time.
        result = self.world.wait(seconds)
        if not result.success:
            raise RuntimeError(result.message)
        self.spin()

    def move(self, device, positions):
        self.joint_target[device].publish(JointTrajectory(
            joint_names=list(self.last[device].name),
            points=[JointTrajectoryPoint(positions=positions, time_from_start=Duration(sec=1))]))
        self.spin()
        self.advance(1.5)
        return abs(self.last[device].position[0] - positions[0])

    def goal(self, name, request):
        """Send a goal and wait in world time until it ends: its result object."""
        sent = {**self.goals, **self.more}[name].send_goal_async(Json.Goal(request=json.dumps(request)))
        self.wait(sent.done, 30.)
        if not sent.result().accepted:
            raise RuntimeError(f'{name} refused its goal')
        reply = sent.result().get_result_async()
        while not reply.done():
            self.advance(.5)  # a goal's end ends the wait
        return json.loads(reply.result().result.response)

    def tcp(self):
        """gripper/tcp in arm/base, from the flange's pose_state and the rig's gripper frames."""
        def matrix(translation, rotation):
            result = np.eye(4)
            result[:3, :3], result[:3, 3] = Rotation.from_quat(rotation).as_matrix(), translation
            return result
        frames = catalog_profiles(project_root(), 'robocasa/robocasa-panda-omron')['gripper']['frames']
        t, q = self.last['pose'].transforms[0].translation, self.last['pose'].transforms[0].rotation
        pose = matrix([t.x, t.y, t.z], [q.x, q.y, q.z, q.w])
        for name in ('base', 'tcp'):
            pose = pose @ matrix(frames[name]['translation_m'], frames[name]['rotation_xyzw'])
        return np.r_[pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_quat()]

    def reach(self, forward):
        """How far the TCP moves forward, and the move's result, after a move goal forward metres ahead of it."""
        start = self.tcp()
        result = self.goal('arm/move', {'pose': [start[0] + forward, *start[1:]], 'profile': 'approach'})
        self.spin()
        return self.tcp()[0] - start[0], result

    def grip(self, target):
        self.gripper_target.publish(Float64(data=target))
        self.spin()
        self.advance(.6)
        return self.last['gripper'].position[0]

    def turn(self, seconds, rate=.5):
        # The base stops 0.5 s of world time after the last twist, so keep sending.
        twist = Twist()
        twist.angular.z = rate
        for _ in range(round(seconds / .25)):
            self.velocity.publish(twist)
            self.spin()
            self.advance(.25)
        self.advance(1.)
        odometry = self.last['base'].pose.pose.orientation
        return odometry.z, abs(self.last['base'].twist.twist.angular.z)

    def run_hexashell(self):
        """The hexashell configuration: a move of gripper/tcp forward and back, a grasp and a release, a drive and
        the lift, each by its goal."""
        self.advance(.2)
        self.wait(lambda: all(k in self.last for k in ('arm', 'pose', 'torso', 'base')))
        tcp = [float(v) for v in self.tcp()]
        forward = self.goal('arm/move', {'pose': [tcp[0] + .06, *tcp[1:]]})
        back = self.goal('arm/move', {'pose': tcp, 'speed_m_s': .1})
        if any(result['stop_reason'] != 'reached' for result in (forward, back)) \
                or abs(forward['pose'][0] - tcp[0] - .06) > .01 or abs(back['pose'][0] - tcp[0]) > .01:
            raise AssertionError(f'move goals were not reached: {forward=}, {back=}')
        closed, opened = self.goal('gripper/grasp', {}), self.goal('gripper/release', {})
        if closed['width_m'] > .004 or opened['width_m'] < .07:
            raise AssertionError(f'the fingers did not close and open: {closed=}, {opened=}')
        # Back from the counter first: the lift carries the arm, and under a cabinet the hand would press on it.
        driven = self.goal('base/drive', {'pose': [-.25, 0., .4]})
        self.advance(.5)
        odometry = self.last['base']
        if driven['stop_reason'] != 'reached' or abs(odometry.pose.pose.position.x + .25) > .02 \
                or abs(odometry.twist.twist.angular.z) > .05:
            raise AssertionError(f'the base did not drive and stop: {driven=}')
        lifted = self.goal('torso/move', {'height_m': .15})
        if lifted['stop_reason'] != 'reached' or abs(self.last['torso'].position[0] - .15) > .005:
            raise AssertionError(f'the lift did not reach its height: {lifted=}')
        if not all(self.image_count.values()):
            raise AssertionError('missing observation camera stream')
        print(json.dumps({'result': 'PASS', 'tcp_forward_m': forward['pose'][0] - tcp[0],
                          'move_steps': [forward['steps'], back['steps']],
                          'gripper_width_m': {'closed': closed['width_m'], 'opened': opened['width_m']},
                          'torso_m': lifted['height_m'], 'base_pose': driven['pose'],
                          'image_count': self.image_count}), flush=True)

    def run(self):
        goals = lambda: all(client.server_is_ready() for client in self.goals.values())  # noqa: E731
        every = lambda: goals() and all(client.server_is_ready() for client in self.more.values())  # noqa: E731
        self.wait(lambda: every() or (self.joint_target['arm'].get_subscription_count() or goals()) and all(
            p.get_subscription_count() for p in (self.joint_target['torso'], self.velocity)))
        if every():
            return self.run_hexashell()
        self.advance(.2)
        self.wait(lambda: all(k in self.last for k in ('arm', 'torso', 'gripper', 'base')))
        if goals():
            self.wait(lambda: 'pose' in self.last)
            (forward, there), (back, again) = self.reach(.06), self.reach(-.06)
            if any(result['stop_reason'] != 'reached' for result in (there, again)) or abs(forward - .06) > .02 \
                    or abs(back + .06) > .02:
                raise AssertionError(f'move goals were not reached: {forward=}, {back=}, {there=}, {again=}')
            closed = self.goal('gripper/grasp', {})
            opened = self.goal('gripper/release', {})
            if closed['opening'] > .1 or opened['opening'] < .9:
                raise AssertionError(f'grasp and release did not close and open the fingers: {closed=}, {opened=}')
            moved = {'tcp_forward_m': forward, 'gripper': {'closed': closed['opening'], 'opened': opened['opening']}}
        else:
            start = list(self.last['arm'].position)
            error = self.move('arm', [start[0] + .1, *start[1:]])
            if error > .04:
                raise AssertionError(f'arm joint target was not reached: {error=}')
            closed, opened = self.grip(1.), self.grip(-1.)
            if (closed, opened) != (1., -1.):
                raise AssertionError(f'gripper command did not reach its limits: {closed=}, {opened=}')
            moved = {'arm_error_rad': error, 'gripper': {'closed': closed, 'opened': opened}}
        torso_error = self.move('torso', [.15])
        if torso_error > .02:
            raise AssertionError(f'torso joint target was not reached: {torso_error=}')
        turned, residual = self.turn(1.)
        if turned < .05 or residual > .05:
            raise AssertionError(f'base did not turn and stop: {turned=}, {residual=}')
        if not all(self.image_count.values()):
            raise AssertionError('missing observation camera stream')
        print(json.dumps({'result': 'PASS', **moved, 'torso_error_m': torso_error,
                          'base_odometry_qz': turned, 'image_count': self.image_count}), flush=True)


def main():
    rclpy.init()
    node = ControlDemo()
    try:
        node.run()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
