"""Finite ROS-only exercise of the arm, gripper and camera endpoints; not a task policy."""
import json
import time

import rclpy
from builtin_interfaces.msg import Duration
from custom_interfaces.action import Json
from custom_interfaces.srv import Wait
from geometry_msgs.msg import Transform, Vector3
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState, MultiDOFJointState
from std_msgs.msg import Float64
from trajectory_msgs.msg import (JointTrajectory, JointTrajectoryPoint, MultiDOFJointTrajectory,
                                 MultiDOFJointTrajectoryPoint)

from kinex_sim.clients import WorldClockClient
from kinex_sim_runtime.devices import STREAM_QOS

CAMERAS = ('camera_agentview', 'camera_wrist')


class ControlDemo(Node):
    def __init__(self):
        super().__init__('libero_control_demo')
        self.last, self.image_count = {}, dict.fromkeys(CAMERAS, 0)
        for device in ('arm', 'gripper'):
            self.create_subscription(JointState, f'{device}/joint_state',
                                     lambda m, d=device: self.last.update({d: m}), STREAM_QOS)
        for camera in CAMERAS:
            self.create_subscription(Image, f'{camera}/image', lambda m, c=camera: self.on_image(c, m),
                                     qos_profile_sensor_data)
        self.create_subscription(MultiDOFJointState, 'arm/pose_state', lambda m: self.last.update({'pose': m}),
                                 STREAM_QOS)
        # The arm takes joint targets, or in the osc configuration flange pose targets.
        self.joint_target = self.create_publisher(JointTrajectory, 'arm/joint_target', 1)
        self.pose_target = self.create_publisher(MultiDOFJointTrajectory, 'arm/pose_target', 1)
        self.gripper_target = self.create_publisher(Float64, 'gripper/target', 1)
        self.actions = {name: ActionClient(self, Json, name)
                        for name in ('arm/move', 'gripper/grasp', 'gripper/release')}
        self.world = WorldClockClient(self)

    def on_image(self, camera, msg):
        if msg.encoding != 'rgb8' or len(msg.data) != msg.width * msg.height * 3:
            raise AssertionError(f'invalid {camera} RGB image')
        self.image_count[camera] += 1
        self.last[camera] = msg

    def wait(self, predicate, timeout=120.):
        deadline = time.monotonic() + timeout
        while rclpy.ok() and time.monotonic() < deadline:
            if predicate():
                return
            rclpy.spin_once(self, timeout_sec=.02)
        raise RuntimeError('timed out waiting for the LIBERO graph')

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

    def move(self, positions):
        self.joint_target.publish(JointTrajectory(joint_names=list(self.last['arm'].name), points=[
            JointTrajectoryPoint(positions=positions, time_from_start=Duration(sec=1))]))
        self.spin()
        self.advance(1.2)
        return abs(self.last['arm'].position[0] - positions[0])

    def lift(self, height):
        """How far the flange rises after a pose target height metres above it."""
        start = self.last['pose'].transforms[0]
        position = start.translation
        target = Transform(translation=Vector3(x=position.x, y=position.y, z=position.z + height),
                           rotation=start.rotation)
        message = MultiDOFJointTrajectory(joint_names=['flange'], points=[
            MultiDOFJointTrajectoryPoint(transforms=[target], time_from_start=Duration(sec=1))])
        message.header.frame_id = 'arm/base'
        self.pose_target.publish(message)
        self.spin()
        self.advance(2.)
        return self.last['pose'].transforms[0].translation.z - position.z

    def grip(self, target):
        self.gripper_target.publish(Float64(data=target))
        self.spin()
        self.advance(1.)
        return self.last['gripper'].position[0]

    def act(self, name, **fields):
        sent = self.actions[name].send_goal_async(Json.Goal(request=json.dumps(fields)))
        self.wait(sent.done)
        handle = sent.result()
        if not handle.accepted:
            raise RuntimeError(f'{name} rejected')
        result = handle.get_result_async()
        until_done = self.world.client.call_async(Wait.Request(seconds=float('inf')))
        self.wait(until_done.done)
        if not until_done.result().success:
            raise RuntimeError(until_done.result().message)
        self.wait(result.done)
        reply = result.result().result
        if not reply.success:
            raise RuntimeError(f'{name} failed: {reply.message}')
        stamp = until_done.result().time_s
        self.wait(lambda: all(c in self.last and self.last[c].header.stamp.sec
                              + self.last[c].header.stamp.nanosec * 1e-9 >= stamp - 1e-9 for c in CAMERAS))
        return json.loads(reply.response)

    def run(self):
        self.wait(lambda: (self.joint_target.get_subscription_count() or self.pose_target.get_subscription_count())
                  and self.gripper_target.get_subscription_count() or
                  self.world.client.service_is_ready() and all(a.server_is_ready() for a in self.actions.values()))
        if self.actions['arm/move'].server_is_ready():
            self.wait(lambda: 'pose' in self.last)
            p = self.last['pose'].transforms[0].translation
            lift = self.act('arm/move', position_m=[p.x, p.y, p.z + .03])
            self.act('arm/move', position_m=[p.x, p.y, p.z])
            closed = self.act('gripper/grasp')
            opened = self.act('gripper/release')
            if opened['opening'] <= closed['opening'] + .25:
                raise AssertionError('gripper did not open after closing')
            print(json.dumps({'result': 'PASS', 'lift': lift, 'closed': closed, 'opened': opened,
                              'image_count': self.image_count}), flush=True)
            return
        self.advance(.2)
        if self.pose_target.get_subscription_count():
            self.wait(lambda: 'pose' in self.last and 'gripper' in self.last)
            rise = self.lift(.03)
            if abs(rise - .03) > .005:
                raise AssertionError(f'flange pose target was not reached: rise={rise}')
            if abs(self.lift(-.03) + .03) > .005:
                raise AssertionError('flange pose trajectory did not return to its start')
            arm = {'flange_rise_m': rise}
        else:
            self.wait(lambda: 'arm' in self.last and 'gripper' in self.last)
            start = list(self.last['arm'].position)
            joint_error = self.move([start[0] + .1, *start[1:]])
            if joint_error > .04:
                raise AssertionError(f'joint target was not reached: error={joint_error}')
            if self.move(start) > .04:
                raise AssertionError('joint trajectory did not return to its start')
            arm = {'joint_error_rad': joint_error}
        closed, opened = self.grip(0.), self.grip(.04)
        if opened <= closed + .01:
            raise AssertionError('gripper did not open after closing')
        if not all(self.image_count.values()):
            raise AssertionError('missing observation camera stream')
        print(json.dumps({'result': 'PASS', **arm,
                          'finger_joint1_m': {'closed': closed, 'opened': opened},
                          'image_count': self.image_count}), flush=True)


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
