"""Finite ROS-only exercise of the base, torso, arm, gripper and camera endpoints; not a task policy. By default,
the basic configuration, the arm and gripper take joint and grip targets; in the handcrafted configuration they take goals
(move, grasp, release); in the hexashell configuration every actuator takes its own goals."""
import json

from custom_interfaces.action import Json
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from sensor_msgs.msg import MultiDOFJointState
from std_msgs.msg import Float64
from trajectory_msgs.msg import JointTrajectory

from kinex_sim.catalog.robots import catalog_profiles
from kinex_sim.project import project_root
from kinex_sim_runtime import demo
from robocasa_adapter.configurations.geometry import matrix, pose_of

CAMERAS = ('camera_left', 'camera_right', 'camera_wrist')


class ControlDemo(demo.Demo):
    def __init__(self):
        super().__init__('robocasa_control_demo')
        for device in ('arm', 'torso', 'gripper'):
            self.watch(device, f'{device}/joint_state')
        self.watch('base', 'base/odometry', Odometry)
        self.watch('pose', 'arm/pose_state', MultiDOFJointState)
        # The arm and gripper take joint and grip targets, or in the handcrafted configuration goals.
        self.arm_target, self.torso_target = (self.create_publisher(JointTrajectory, f'{device}/joint_target', 1)
                                              for device in ('arm', 'torso'))
        self.gripper_target = self.create_publisher(Float64, 'gripper/target', 1)
        self.move, self.grasp, self.release = self.goals = [
            ActionClient(self, Json, name) for name in ('arm/move', 'gripper/grasp', 'gripper/release')]
        # In the hexashell configuration the base and the torso take goals too, and no targets.
        self.drive, self.lift = self.more = [ActionClient(self, Json, name) for name in ('base/drive', 'torso/move')]
        self.velocity = self.create_publisher(Twist, 'base/velocity', 1)

    def tcp(self):
        """gripper/tcp in arm/base, from the flange's pose_state and the rig's gripper frames."""
        self.wait(lambda: 'pose' in self.last)
        frames = catalog_profiles(project_root(), 'robocasa/robocasa-panda-omron')['gripper']['frames']
        t, q = self.last['pose'].transforms[0].translation, self.last['pose'].transforms[0].rotation
        pose = matrix([t.x, t.y, t.z, q.x, q.y, q.z, q.w])
        for name in ('base', 'tcp'):
            pose = pose @ matrix([*frames[name]['translation_m'], *frames[name]['rotation_xyzw']])
        return pose_of(pose).tolist()

    def reach(self, forward):
        """How far the TCP moves forward after a move goal forward metres ahead of it."""
        start = self.tcp()
        self.goal(self.move, pose=[start[0] + forward, *start[1:]], profile='approach')
        self.spin()
        return self.tcp()[0] - start[0]

    def run(self):
        goals = lambda: all(client.server_is_ready() for client in self.goals)  # noqa: E731
        every = lambda: goals() and all(client.server_is_ready() for client in self.more)  # noqa: E731
        self.wait(lambda: every() or (self.arm_target.get_subscription_count() or goals()) and all(
            p.get_subscription_count() for p in (self.torso_target, self.velocity)), timeout=180)
        self.advance(.2)
        self.wait(lambda: all(k in self.last for k in ('arm', 'torso', 'gripper', 'base')))
        report = self.hexashell() if every() else self.standard(goals())
        for camera in CAMERAS:
            self.frame(camera)
        print(json.dumps({'result': 'PASS', **report}), flush=True)

    def hexashell(self):
        """A move of gripper/tcp forward and back, a grasp and a release, a drive and the lift, each by its goal."""
        tcp = self.tcp()
        forward = self.goal(self.move, pose=[tcp[0] + .06, *tcp[1:]])
        back = self.goal(self.move, pose=tcp, speed_m_s=.1)
        if any(result['stop_reason'] != 'reached' for result in (forward, back)) \
                or abs(forward['pose'][0] - tcp[0] - .06) > .01 or abs(back['pose'][0] - tcp[0]) > .01:
            raise AssertionError(f'move goals were not reached: {forward=}, {back=}')
        closed, opened = self.goal(self.grasp), self.goal(self.release)
        if closed['width_m'] > .004 or opened['width_m'] < .07:
            raise AssertionError(f'the fingers did not close and open: {closed=}, {opened=}')
        # Back from the counter first: the lift carries the arm, and under a cabinet the hand would press on it.
        driven = self.goal(self.drive, pose=[-.25, 0., .4])
        self.advance(.5)
        odometry = self.last['base']
        if driven['stop_reason'] != 'reached' or abs(odometry.pose.pose.position.x + .25) > .02 \
                or abs(odometry.twist.twist.angular.z) > .05:
            raise AssertionError(f'the base did not drive and stop: {driven=}')
        lifted = self.goal(self.lift, height_m=.15)
        if lifted['stop_reason'] != 'reached' or abs(self.last['torso'].position[0] - .15) > .005:
            raise AssertionError(f'the lift did not reach its height: {lifted=}')
        return {'tcp_forward_m': forward['pose'][0] - tcp[0], 'move_steps': [forward['steps'], back['steps']],
                'gripper_width_m': {'closed': closed['width_m'], 'opened': opened['width_m']},
                'torso_m': lifted['height_m'], 'base_pose': driven['pose']}

    def standard(self, goals):
        if goals:
            forward, back = self.reach(.06), self.reach(-.06)
            if abs(forward - .06) > .02 or abs(back + .06) > .02:
                raise AssertionError(f'move goals were not reached: {forward=}, {back=}')
            closed, opened = self.goal(self.grasp)['opening'], self.goal(self.release)['opening']
            if closed > .1 or opened < .9:
                raise AssertionError(f'grasp and release did not close and open the fingers: {closed=}, {opened=}')
            moved = {'tcp_forward_m': forward}
        else:
            error = self.swing(self.arm_target, 'arm', .1)
            if error > .04:
                raise AssertionError(f'arm joint target was not reached: {error=}')
            (closed,), (opened,) = (self.grip({'gripper': self.gripper_target}, target) for target in (1., -1.))
            if (closed, opened) != (1., -1.):
                raise AssertionError(f'gripper command did not reach its limits: {closed=}, {opened=}')
            moved = {'arm_error_rad': error}
        torso_error = self.swing(self.torso_target, 'torso', .15 - self.last['torso'].position[0])
        if torso_error > .02:
            raise AssertionError(f'torso joint target was not reached: {torso_error=}')
        return {**moved, 'gripper': {'closed': closed, 'opened': opened}, 'torso_error_m': torso_error,
                'base_odometry_qz': self.turn(self.velocity)}


def main():
    demo.run(ControlDemo)


if __name__ == '__main__':
    main()
