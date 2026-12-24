"""What every control demo shares: a ROS-only node that watches and commands devices and waits in world time."""
import json
import time

import rclpy
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from custom_interfaces.action import Json
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from kinex_sim.clients import WorldClockClient
from kinex_sim_runtime.devices import FRAME_QOS, STREAM_QOS


class Demo(Node):
    def __init__(self, name):
        super().__init__(name)
        self.last = {}  # the latest message of each topic watched
        self.watch("clock", "/clock", Clock)
        self.world = WorldClockClient(self)

    def watch(self, key, topic, kind=JointState):
        self.create_subscription(kind, topic, lambda msg: self.last.update({key: msg}), STREAM_QOS)

    def frame(self, camera, depth=True):
        """The camera's current frame as a reader takes it: subscribe, then the first
        image and, for RGB-D, the equally stamped depth."""
        received = {"image": [], "depth": []}
        names = ("image", "depth") if depth else ("image",)
        subscriptions = [self.create_subscription(Image, f"{camera}/{name}",
                                                  lambda msg, name=name: received[name].append(msg),
                                                  FRAME_QOS) for name in names]

        def pair():
            depths = {(m.header.stamp.sec, m.header.stamp.nanosec): m for m in received["depth"]}
            for image in received["image"]:
                stamp = image.header.stamp.sec, image.header.stamp.nanosec
                if not depth or stamp in depths:
                    return image, depths.get(stamp)
        try:
            image, registered = self.wait(pair, timeout=120)
        finally:
            for subscription in subscriptions:
                self.destroy_subscription(subscription)
        if image.encoding != "rgb8" or len(image.data) != image.width * image.height * 3:
            raise AssertionError(f"invalid {camera} image")
        if depth and (registered.encoding != "16UC1" or registered.header != image.header
                      or (registered.width, registered.height) != (image.width, image.height)):
            raise AssertionError(f"invalid registered {camera} depth image")
        return image

    def wait(self, predicate, timeout=30):
        """Spin until predicate returns something true, and return that."""
        end = time.monotonic() + timeout
        while rclpy.ok() and time.monotonic() < end:
            if found := predicate():
                return found
            rclpy.spin_once(self, timeout_sec=0.02)
        raise RuntimeError("timed out waiting for ROS graph or control result")

    def spin(self, seconds=0.1):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.01)

    def sim_time(self):
        stamp = self.last["clock"].clock
        return stamp.sec + stamp.nanosec * 1e-9

    def advance(self, duration_s=2.04):
        result = self.world.wait(duration_s, timeout_s=600.)
        if not result.success:
            raise RuntimeError(f"world wait failed: {result.message}")
        self.wait(lambda: self.last.get("clock") and self.sim_time() + 1e-9 >= result.time_s)
        self.spin()  # allow observation callbacks to drain

    def trajectory(self, device, positions):
        """A one-second joint trajectory in the names device reports."""
        return JointTrajectory(joint_names=list(self.last[device].name), points=[
            JointTrajectoryPoint(positions=positions, time_from_start=Duration(sec=1))])

    def swing(self, publisher, device, offset):
        """Move device's first joint by offset; returns how far it ends from there."""
        start = list(self.last[device].position)
        publisher.publish(self.trajectory(device, [start[0] + offset, *start[1:]]))
        self.spin()
        self.advance()
        return abs(self.last[device].position[0] - start[0] - offset)

    def grip(self, grippers, target):
        """Command grippers, each device's publisher; returns the positions they report a second later."""
        for publisher in grippers.values():
            publisher.publish(Float64(data=target))
        self.spin()
        self.advance(1.)
        return [self.last[device].position[0] for device in grippers]

    def turn(self, publisher):
        """Turn the base for a second, check that it turned and stopped, and return its odometry's qz."""
        twist = Twist()
        twist.angular.z = .5
        for _ in range(4):  # the base stops 0.5 s of world time after the last twist, so keep sending
            publisher.publish(twist)
            self.spin()
            self.advance(.25)
        self.advance(1.)
        turned, residual = self.last["base"].pose.pose.orientation.z, abs(self.last["base"].twist.twist.angular.z)
        if turned < .05 or residual > .05:
            raise AssertionError(f"base did not turn and stop: {turned=}, {residual=}")
        return turned

    def send(self, client, goal):
        """Send a goal and return its handle once the world has accepted it."""
        sent = client.send_goal_async(Json.Goal(request=json.dumps(goal)))
        self.wait(sent.done)
        if not sent.result().accepted:
            raise AssertionError(f"the world did not accept the goal {goal}")
        return sent.result()

    def goal(self, client, **goal):
        """Send a goal and wait in world time until it ends; returns its result object."""
        reply = self.send(client, goal).get_result_async()
        while not reply.done():
            self.advance(.5)
        response = reply.result()
        if response.status != GoalStatus.STATUS_SUCCEEDED:
            raise AssertionError(f"{client._action_name} {goal} failed: {response.result.message}")
        return json.loads(response.result.response)


def run(demo):
    rclpy.init()
    node = demo()
    try:
        node.run()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
