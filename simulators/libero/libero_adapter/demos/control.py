"""Finite ROS-only exercise of the arm, gripper and camera endpoints; not a task policy."""
import json

from builtin_interfaces.msg import Duration
from custom_interfaces.action import Json
from geometry_msgs.msg import Transform, Vector3
from rclpy.action import ActionClient
from sensor_msgs.msg import MultiDOFJointState
from std_msgs.msg import Float64
from trajectory_msgs.msg import JointTrajectory, MultiDOFJointTrajectory, MultiDOFJointTrajectoryPoint

from kinex_sim_runtime import demo

CAMERAS = ('camera_agentview', 'camera_wrist')


class ControlDemo(demo.Demo):
    def __init__(self):
        super().__init__('libero_control_demo')
        for device in ('arm', 'gripper'):
            self.watch(device, f'{device}/joint_state')
        self.watch('pose', 'arm/pose_state', MultiDOFJointState)
        # The arm takes joint targets, or in the osc configuration flange pose targets.
        self.joint_target = self.create_publisher(JointTrajectory, 'arm/joint_target', 1)
        self.pose_target = self.create_publisher(MultiDOFJointTrajectory, 'arm/pose_target', 1)
        self.gripper_target = self.create_publisher(Float64, 'gripper/target', 1)
        # In the visual configuration both take goals, and no targets.
        self.move, self.grasp, self.release = self.goals = [
            ActionClient(self, Json, name) for name in ('arm/move', 'gripper/grasp', 'gripper/release')]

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
        self.advance()
        return self.last['pose'].transforms[0].translation.z - position.z

    def run(self):
        goals = lambda: all(client.server_is_ready() for client in self.goals)  # noqa: E731
        self.wait(lambda: goals() or self.gripper_target.get_subscription_count() and (
            self.joint_target.get_subscription_count() or self.pose_target.get_subscription_count()), timeout=120)
        self.advance(.2)
        self.wait(lambda: all(key in self.last for key in ('arm', 'gripper')))
        if goals():
            self.wait(lambda: 'pose' in self.last)
            p = self.last['pose'].transforms[0].translation
            arm = {'lift': self.goal(self.move, position_m=[p.x, p.y, p.z + .03])}
            self.goal(self.move, position_m=[p.x, p.y, p.z])
            closed, opened = self.goal(self.grasp)['opening'], self.goal(self.release)['opening']
            least = .25  # of the gripper's opening
        else:
            if self.pose_target.get_subscription_count():
                self.wait(lambda: 'pose' in self.last)
                rise, back = self.lift(.03), self.lift(-.03)
                if max(abs(rise - .03), abs(back + .03)) > .005:
                    raise AssertionError(f'flange pose targets were not reached: {rise=}, {back=}')
                arm = {'flange_rise_m': rise}
            else:
                errors = [self.swing(self.joint_target, 'arm', offset) for offset in (.1, -.1)]
                if max(errors) > .04:
                    raise AssertionError(f'joint targets were not reached: {errors=}')
                arm = {'joint_errors_rad': errors}
            (closed,), (opened,) = (self.grip({'gripper': self.gripper_target}, target) for target in (0., .04))
            least = .01  # metres of finger_joint1
        if opened <= closed + least:
            raise AssertionError(f'gripper did not open after closing: {closed=}, {opened=}')
        for camera in CAMERAS:
            self.frame(camera, depth=False)
        print(json.dumps({'result': 'PASS', **arm, 'gripper': {'closed': closed, 'opened': opened}}), flush=True)


def main():
    demo.run(ControlDemo)


if __name__ == '__main__':
    main()
