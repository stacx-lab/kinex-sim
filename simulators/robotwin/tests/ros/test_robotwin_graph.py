"""The RoboTwin graph: native joint names, normalized grippers, RGB-D and spectators, and the goal configuration's
goals beside the targets."""
import json

import numpy as np
import pytest
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from custom_interfaces.action import Json
from rclpy.action import ActionClient
from sensor_msgs.msg import CameraInfo, Image, JointState, MultiDOFJointState
from std_msgs.msg import Float64
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from robotwin_adapter.configurations.goal import mover
from kinex_sim_runtime.devices import STREAM_QOS
from tests.ros.support import Graph, ended, execute, seconds

# Scene construction runs upstream's expert dry run; allow minutes to start.
STARTUP_S = 600.


@pytest.mark.parametrize("mode", ["stepped", "realtime"])
def test_robotwin_graph_serves_its_devices(tmp_path, mode):
    graph = Graph(tmp_path, backend="robotwin", mode=mode, spectators=True, startup_s=STARTUP_S)
    node, last = graph.node, {}
    try:
        for kind, topic, key in ((JointState, "left_arm/joint_state", "arm"),
                                 (JointState, "left_gripper/joint_state", "gripper"),
                                 (CameraInfo, "head_camera/camera_info", "info"),
                                 (Image, "world/spectator/third_person/image_raw", "spectator")):
            node.create_subscription(kind, topic, lambda msg, k=key: last.update({k: msg}), STREAM_QOS)
        joint_target = node.create_publisher(JointTrajectory, "left_arm/joint_target", 1)
        gripper_target = node.create_publisher(Float64, "left_gripper/target", 1)
        stop = node.create_client(Trigger, "left_arm/stop")
        graph.until(lambda: joint_target.get_subscription_count() and gripper_target.get_subscription_count()
                    and stop.service_is_ready())
        # Targets on topics are the standard devices' commands: no goal is served.
        assert not any("/move/" in name or "/grasp/" in name for name, _ in node.get_topic_names_and_types())
        assert not node.count_publishers("left_arm/pose_state")
        assert graph.wait(.2).success
        graph.until(lambda: all(k in last for k in ("arm", "gripper", "info", "spectator")))
        assert last["arm"].name == [f"fl_joint{i}" for i in range(1, 7)]
        assert last["gripper"].name == ["left_gripper"]
        assert (last["info"].width, last["info"].height, last["info"].header.frame_id) == (
            320, 240, "head_camera/base")
        assert (last["spectator"].width, last["spectator"].height) == (960, 720)
        target = list(last["arm"].position)
        target[0] += .1
        joint_target.publish(JointTrajectory(joint_names=list(last["arm"].name), points=[
            JointTrajectoryPoint(positions=target, time_from_start=Duration(nanosec=500_000_000))]))
        graph.spin(.1)
        if mode == "stepped":
            # Check tracking during the ramp, before the arm has time to settle at its endpoint.
            assert graph.wait(.24).success
            halfway = target[0] - .1 * (1 - .24 / .5)
            graph.until(lambda: abs(last["arm"].position[0] - halfway) < .01)
        assert graph.wait(1.).success
        graph.spin(.1)
        assert abs(last["arm"].position[0] - target[0]) < .03
        assert graph.call(stop, Trigger.Request()).success
        opened = last["gripper"].position[0]
        gripper_target.publish(Float64(data=0.))
        graph.spin(.1)
        assert graph.wait(1.5).success
        graph.spin(.1)
        assert last["gripper"].position[0] < opened - .5
        image, depth = graph.frame("left_camera", depth=True)
        assert image.header.frame_id == depth.header.frame_id == "left_camera/base"
        assert (depth.encoding, depth.width, depth.height) == ("16UC1", 320, 240)
        assert (np.frombuffer(bytes(depth.data), np.uint16) > 0).mean() > .9
        before = seconds(last["spectator"].header.stamp)
        assert graph.wait(.2).success
        graph.until(lambda: seconds(last["spectator"].header.stamp) > before)
    finally:
        graph.close()


def response(graph, handle):
    """A finished Json goal's result object."""
    reply = handle.get_result_async()
    graph.until(reply.done)
    return json.loads(reply.result().result.response)


def test_the_goal_configuration_serves_goals_beside_the_targets(tmp_path):
    """With the goal configuration the arms and grippers take goals beside their targets on topics. A move takes the
    TCP to a pose through the arm's joints and ends done; a grasp closes the empty fingers and a release opens them; a
    pose beyond reach ends unreachable as it starts; a joint target ends the arm's goal, and a newer goal takes the arm
    back from the target."""
    graph = Graph(tmp_path, backend="robotwin", mode="stepped", startup_s=STARTUP_S, configuration="goal")
    node, last = graph.node, {}
    try:
        for kind, topic, key in ((JointState, "left_arm/joint_state", "arm"),
                                 (JointState, "left_gripper/joint_state", "gripper"),
                                 (MultiDOFJointState, "left_arm/pose_state", "flange")):
            node.create_subscription(kind, topic, lambda msg, k=key: last.update({k: msg}), STREAM_QOS)
        move = ActionClient(node, Json, "left_arm/move")
        grasp, release = (ActionClient(node, Json, f"left_gripper/{name}") for name in ("grasp", "release"))
        joint_target = node.create_publisher(JointTrajectory, "left_arm/joint_target", 1)
        gripper_target = node.create_publisher(Float64, "left_gripper/target", 1)
        graph.until(lambda: all(client.server_is_ready() for client in (move, grasp, release))
                    and joint_target.get_subscription_count() and gripper_target.get_subscription_count())
        assert graph.wait(.2).success
        graph.until(lambda: all(k in last for k in ("arm", "gripper", "flange")))
        assert last["arm"].name == [f"fl_joint{i}" for i in range(1, 7)] and last["gripper"].name == ["left_gripper"]
        assert (last["flange"].header.frame_id, list(last["flange"].joint_names)) == ("left_arm/base", ["flange"])

        def tcp():
            """The TCP, which move goals control, where the measured flange puts it."""
            pose = last["flange"].transforms[0]
            t, q = pose.translation, pose.rotation
            return mover.tcp(np.array([t.x, t.y, t.z, q.x, q.y, q.z, q.w]))

        def lifted(dz):
            """The move goal that lifts the TCP by dz from where it is, and its pose."""
            pose = tcp() + np.r_[0., 0., dz, 0., 0., 0., 0.]
            return Json.Goal(request=json.dumps({"pose": pose.tolist()})), pose

        def run(client, goal, limit=3.):
            handle = execute(graph, client, goal)
            assert graph.wait(None, 120., goals=[handle], limit=limit).finished == [True]
            status, _, text = ended(graph, handle)
            graph.spin(.1)
            return status, text, response(graph, handle)

        # A move lifts the TCP 5 cm through the arm's joints and ends done there.
        goal, pose = lifted(.05)
        status, text, done = run(move, goal)
        assert (status, done["stop_reason"]) == (GoalStatus.STATUS_SUCCEEDED, "done") and text.startswith("done: "), text
        assert done["position_error_m"] < .01 and np.linalg.norm(tcp()[:3] - pose[:3]) < .01
        # A grasp closes the empty fingers to their stop, and a release opens them again.
        status, _, closed = run(grasp, Json.Goal(request="{}"), 2.)
        assert (status, closed["stop_reason"]) == (GoalStatus.STATUS_SUCCEEDED, "reached") and closed["opening"] < .25
        status, _, opened = run(release, Json.Goal(request="{}"), 2.)
        assert status == GoalStatus.STATUS_SUCCEEDED and opened["opening"] > .95
        # A pose a metre above is beyond reach: the goal ends as it starts.
        status, text, refused = run(move, lifted(1.)[0])
        assert (status, refused["stop_reason"]) == (GoalStatus.STATUS_ABORTED, "unreachable"), text
        # A joint target takes the arm from its goal, and a newer goal takes it back from the target.
        rising = execute(graph, move, lifted(.1)[0])
        assert graph.wait(.08).success
        joint_target.publish(JointTrajectory(joint_names=list(last["arm"].name), points=[
            JointTrajectoryPoint(positions=list(last["arm"].position), time_from_start=Duration(nanosec=40_000_000))]))
        graph.spin(.2)
        status, success, text = ended(graph, rising)
        assert (status, success) == (GoalStatus.STATUS_ABORTED, False) and text.startswith("replaced by a command"), text
        assert graph.wait(.2).success
        graph.spin(.1)
        goal, pose = lifted(-.05)
        status, text, lowered = run(move, goal)
        assert (status, lowered["stop_reason"]) == (GoalStatus.STATUS_SUCCEEDED, "done"), text
        assert np.linalg.norm(tcp()[:3] - pose[:3]) < .01
        # The cameras stay RGB-D, as the standard devices'.
        image, depth = graph.frame("left_camera", depth=True)
        assert image.header.frame_id == depth.header.frame_id == "left_camera/base" and depth.encoding == "16UC1"
    finally:
        graph.close()
