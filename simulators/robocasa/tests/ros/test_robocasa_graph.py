"""The RoboCasa graph: base velocity and odometry, torso, the arm's flange pose targets, gripper and RGB; in the
basic configuration the arm's joint targets and RGB-D; in the hexashell configuration every actuator's goals."""
import json

from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from custom_interfaces.action import Json
from geometry_msgs.msg import Transform, Twist, Vector3
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState, MultiDOFJointState
from rclpy.action import ActionClient
from std_msgs.msg import Bool, Float64, Header
from std_srvs.srv import Trigger
from trajectory_msgs.msg import (JointTrajectory, JointTrajectoryPoint, MultiDOFJointTrajectory,
                                 MultiDOFJointTrajectoryPoint)

from kinex_sim_runtime.devices import STREAM_QOS
from tests.ros.support import Graph, ended, execute, seconds


def test_robocasa_graph_serves_its_mobile_devices(tmp_path):
    # Launched in the target split's kitchen 4: the scene options reach the backend through the launch files.
    graph = Graph(tmp_path, backend='robocasa', mode='stepped', startup_s=120.,
                  scene={'split': 'target', 'layout_id': 4, 'style_id': 4})
    node, last = graph.node, {}
    try:
        for kind, topic, key in ((JointState, 'arm/joint_state', 'arm'),
                                 (MultiDOFJointState, 'arm/pose_state', 'pose'),
                                 (JointState, 'torso/joint_state', 'torso'),
                                 (JointState, 'gripper/joint_state', 'gripper'),
                                 (Odometry, 'base/odometry', 'base')):
            node.create_subscription(kind, topic, lambda msg, k=key: last.update({k: msg}), STREAM_QOS)
        pose_target = node.create_publisher(MultiDOFJointTrajectory, 'arm/pose_target', 1)
        joint_target = node.create_publisher(JointTrajectory, 'arm/joint_target', 1)
        torso = node.create_publisher(JointTrajectory, 'torso/joint_target', 1)
        gripper = node.create_publisher(Float64, 'gripper/target', 1)
        velocity = node.create_publisher(Twist, 'base/velocity', 1)
        stop = node.create_client(Trigger, 'base/stop')
        graph.until(lambda: torso.get_subscription_count() and gripper.get_subscription_count()
                    and velocity.get_subscription_count() and stop.service_is_ready()
                    and pose_target.get_subscription_count())
        assert graph.wait(.1).success
        graph.until(lambda: all(k in last for k in ('arm', 'pose', 'torso', 'gripper', 'base')))
        assert not joint_target.get_subscription_count()  # the arm takes flange poses, which OSC executes
        assert last['arm'].name == [f'robot0_joint{i}' for i in range(1, 8)]
        assert (last['pose'].header.frame_id, list(last['pose'].joint_names)) == ('arm/base', ['flange'])
        assert last['torso'].name == ['mobilebase0_joint_torso_height']
        assert last['gripper'].name == ['gripper']
        assert (last['base'].header.frame_id, last['base'].child_frame_id) == ('base/odom', 'base/base')

        def moved(duration):
            graph.spin(.1)
            assert graph.wait(duration).success
            graph.spin(.1)

        start = last['pose'].transforms[0]
        reach = Transform(translation=Vector3(x=start.translation.x + .04, y=start.translation.y,
                                              z=start.translation.z), rotation=start.rotation)
        pose_target.publish(MultiDOFJointTrajectory(header=Header(frame_id='arm/base'), joint_names=['flange'], points=[
            MultiDOFJointTrajectoryPoint(transforms=[reach], time_from_start=Duration(sec=1))]))
        moved(2.)
        assert abs(last['pose'].transforms[0].translation.x - reach.translation.x) < .005
        torso.publish(JointTrajectory(joint_names=['mobilebase0_joint_torso_height'], points=[
            JointTrajectoryPoint(positions=[.15], time_from_start=Duration(nanosec=500_000_000))]))
        gripper.publish(Float64(data=1.))
        moved(1.)
        assert abs(last['torso'].position[0] - .15) < .02 and last['gripper'].position[0] == 1.
        # A twist drives the base until 0.5 s of world time after the last one.
        twist = Twist()
        twist.angular.z = .5
        velocity.publish(twist)
        moved(.3)
        assert last['base'].twist.twist.angular.z > .3
        moved(1.)
        yaw = last['base'].pose.pose.orientation.z
        assert abs(last['base'].twist.twist.angular.z) < .05 and yaw > .05
        velocity.publish(twist)
        moved(.2)
        assert graph.call(stop, Trigger.Request()).success
        moved(.3)
        assert abs(last['base'].twist.twist.angular.z) < .05
        # Undeclared axes are refused, which ends the next wait at once and names it; the base stays at rest.
        twist.linear.z = 1.
        velocity.publish(twist)
        graph.spin(.1)
        refused = graph.wait(.3)
        assert not refused.success and '/base/velocity: only linear.x' in refused.message
        moved(.3)
        assert abs(last['base'].twist.twist.angular.z) < .05
        image, _ = graph.frame('camera_wrist')  # the paused world's current frame
        assert image.header.frame_id == 'camera_wrist/base' and len(image.data) == 256 * 256 * 3
        assert seconds(image.header.stamp) == seconds(graph.last['clock'].clock)
        assert not {'/camera_left/depth', '/camera_right/depth', '/camera_wrist/depth'} & {
            name for name, _ in node.get_topic_names_and_types()}
    finally:
        graph.close()
    log = (tmp_path / 'process_0.log').read_text()
    assert 'task description: {"task": "PickPlaceCounterToCabinet", "seed": 0, "instruction": ' in log
    assert 'layout_id=4 split=target style_id=4' in log


def test_robocasa_basic_graph_serves_joint_targets_and_rgbd(tmp_path):
    """In basic the arm takes joint targets, and no pose targets; the cameras add registered depth."""
    graph = Graph(tmp_path, backend='robocasa', mode='stepped', startup_s=120., configuration='basic')
    node, last = graph.node, {}
    try:
        node.create_subscription(JointState, 'arm/joint_state', lambda msg: last.update(arm=msg), STREAM_QOS)
        joint_target = node.create_publisher(JointTrajectory, 'arm/joint_target', 1)
        pose_target = node.create_publisher(MultiDOFJointTrajectory, 'arm/pose_target', 1)
        graph.until(lambda: joint_target.get_subscription_count())
        assert graph.wait(.1).success
        graph.until(lambda: 'arm' in last)
        assert not pose_target.get_subscription_count()
        start = list(last['arm'].position)
        joint_target.publish(JointTrajectory(joint_names=list(last['arm'].name), points=[
            JointTrajectoryPoint(positions=[start[0] + .1, *start[1:]], time_from_start=Duration(sec=1))]))
        graph.spin(.1)
        assert graph.wait(1.5).success
        graph.spin(.1)
        assert abs(last['arm'].position[0] - start[0] - .1) < .02
        image, depth = graph.frame('camera_wrist', depth=True)
        assert image.header.frame_id == 'camera_wrist/base' and depth.encoding == '16UC1'
        assert seconds(depth.header.stamp) == seconds(image.header.stamp)
    finally:
        graph.close()


def test_robocasa_hexashell_graph_serves_goals_and_no_targets(tmp_path):
    """In hexashell every actuator takes its goals and no targets on a topic; the arm reports its torques, the
    gripper whether it holds something, and the cameras add registered depth."""
    graph = Graph(tmp_path, backend='robocasa', mode='stepped', startup_s=120., configuration='hexashell')
    node, last = graph.node, {}
    try:
        for kind, topic, key in ((JointState, 'arm/joint_state', 'arm'), (MultiDOFJointState, 'arm/pose_state', 'pose'),
                                 (JointState, 'torso/joint_state', 'torso'), (Bool, 'gripper/grasped', 'grasped'),
                                 (Odometry, 'base/odometry', 'base')):
            node.create_subscription(kind, topic, lambda msg, k=key: last.update({k: msg}), STREAM_QOS)
        clients = {name: ActionClient(node, Json, name) for name in (
            'arm/move', 'arm/push', 'gripper/grasp', 'gripper/release', 'base/drive', 'torso/move')}
        targets = [node.create_publisher(kind, topic, 1) for kind, topic in (
            (MultiDOFJointTrajectory, 'arm/pose_target'), (JointTrajectory, 'arm/joint_target'),
            (JointTrajectory, 'torso/joint_target'), (Float64, 'gripper/target'), (Twist, 'base/velocity'))]
        stops = {name: node.create_client(Trigger, f'{name}/stop') for name in ('arm', 'gripper', 'base', 'torso')}
        graph.until(lambda: all(client.server_is_ready() for client in clients.values())
                    and all(stop.service_is_ready() for stop in stops.values()), 60.)
        assert graph.wait(.1).success
        graph.until(lambda: all(k in last for k in ('arm', 'pose', 'torso', 'grasped', 'base')))
        assert not any(target.get_subscription_count() for target in targets)
        # The arm's joint_state carries its motor torques, within their limits.
        assert len(last['arm'].effort) == 7 and max(map(abs, last['arm'].effort)) > 1
        assert all(abs(torque) <= limit for torque, limit in zip(last['arm'].effort, (80,) * 5 + (12, 12)))
        assert not last['torso'].effort and last['grasped'].data is False

        def run(name, goal, limit=30.):
            handle = execute(graph, clients[name], Json.Goal(request=json.dumps(goal)))
            assert graph.wait(None, 120., goals=[handle], limit=limit).finished == [True], name
            status, success, text = ended(graph, handle)
            reply = handle.get_result_async()
            graph.until(reply.done)
            graph.spin(.1)
            return status, success, text, json.loads(reply.result().result.response)

        # gripper/tcp from the measured flange by the gripper profile's frames; a move takes it 5 cm along the
        # arm's x.
        import yaml
        from scipy.spatial.transform import Rotation
        from kinex_sim.project import project_root
        frames = yaml.safe_load((project_root() / 'catalog/robots/robocasa/robocasa-panda-omron/devices/gripper/'
                                 'profile.yaml').read_text())['frames']
        flange = last['pose'].transforms[0]
        position = [flange.translation.x, flange.translation.y, flange.translation.z]
        rotation = Rotation.from_quat([flange.rotation.x, flange.rotation.y, flange.rotation.z, flange.rotation.w])
        for frame in (frames['base'], frames['tcp']):
            position = position + rotation.apply(frame['translation_m'])
            rotation = rotation * Rotation.from_quat(frame['rotation_xyzw'])
        tcp = [float(v) for v in (*position, *rotation.as_quat())]
        status, success, text, moved = run('arm/move', {'pose': [tcp[0] + .05, *tcp[1:]]})
        assert (status, success) == (GoalStatus.STATUS_SUCCEEDED, True) and text.startswith('reached: '), text
        assert moved['stop_reason'] == 'reached' and moved['position_error_m'] < .01
        assert abs(moved['pose'][0] - tcp[0] - .05) < .01 and abs(moved['pose'][2] - tcp[2]) < .01
        assert abs(last['pose'].transforms[0].translation.x - flange.translation.x - .05) < .012
        status, success, text, refused = run('arm/move', {'pose': [0, 0, 0]})
        assert (status, success, refused['stop_reason']) == (GoalStatus.STATUS_ABORTED, False, 'invalid'), text
        status, _, _, closed = run('gripper/grasp', {})
        assert status == GoalStatus.STATUS_SUCCEEDED and closed['width_m'] < .004 and not closed['holding']
        assert run('gripper/release', {'opening': .5})[3]['width_m'] > .03
        status, _, _, lifted = run('torso/move', {'height_m': .1})
        assert status == GoalStatus.STATUS_SUCCEEDED and abs(lifted['height_m'] - .1) < .004
        assert abs(last['torso'].position[0] - .1) < .004
        status, _, _, driven = run('base/drive', {'pose': [-.2, 0., .3]})
        assert status == GoalStatus.STATUS_SUCCEEDED and driven['stop_reason'] == 'reached'
        assert abs(last['base'].pose.pose.position.x + .2) < .015
        # A stop ends the device's goal where it is.
        handle = execute(graph, clients['base/drive'], Json.Goal(request=json.dumps({'pose': [-1.5, 0., .3]})))
        assert graph.wait(.5).success
        assert graph.call(stops['base'], Trigger.Request()).success
        assert graph.wait(None, 120., goals=[handle], limit=2.).finished == [True]
        status, success, text = ended(graph, handle)
        assert (status, success) == (GoalStatus.STATUS_ABORTED, False) and 'stopped' in text, text
        assert graph.wait(.5).success
        graph.spin(.1)
        assert -1.2 < last['base'].pose.pose.position.x < -.25
        image, depth = graph.frame('camera_wrist', depth=True)
        assert image.header.frame_id == 'camera_wrist/base' and depth.encoding == '16UC1'
        assert seconds(depth.header.stamp) == seconds(image.header.stamp)
    finally:
        graph.close()
