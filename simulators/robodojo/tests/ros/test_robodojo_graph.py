"""The RoboDojo graph: a Python 3.12 world node proxying Isaac Sim 5.1 in a worker."""
import json

import numpy as np
import psutil
import pytest
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from custom_interfaces.action import Json
from rclpy.action import ActionClient
from sensor_msgs.msg import CameraInfo, Image, JointState, MultiDOFJointState
from custom_interfaces.srv import Json as JsonService
from std_msgs.msg import Bool, Float64
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from kinex_sim_robodojo import move
from kinex_sim_runtime.devices import STREAM_QOS
from tests.ros.support import Graph, ended, execute, seconds

# Isaac Sim boots, compiles shaders and loads the layout before serving.
STARTUP_S = 1200.


def workers(graph):
    """Native worker processes of this graph, identified by its leased ROS domain."""
    found = []
    for process in psutil.process_iter(["cmdline"]):
        try:
            if ("kinex_sim.core.worker_main" in " ".join(process.info["cmdline"] or ())
                    and process.environ().get("ROS_DOMAIN_ID") == str(graph.lease.domain)):
                found.append(process)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return found


def response(graph, handle):
    """A finished Json goal's result object."""
    reply = handle.get_result_async()
    graph.until(reply.done)
    return json.loads(reply.result().result.response)


def test_robodojo_graph_serves_its_devices_and_their_goals_from_a_native_worker(tmp_path):
    graph = Graph(tmp_path, backend="robodojo", mode="stepped", spectators=True, startup_s=STARTUP_S,
                  configuration="goals")
    node, last = graph.node, {}
    try:
        native = workers(graph)
        assert len(native) == 1 and "robodojo-native" in native[0].exe()
        for kind, topic, key in ((JointState, "left_arm/joint_state", "arm"),
                                 (JointState, "right_arm/joint_state", "right"),
                                 (JointState, "left_gripper/joint_state", "gripper"),
                                 (CameraInfo, "head_camera/camera_info", "info"),
                                 (MultiDOFJointState, "left_arm/pose_state", "flange"),
                                 (MultiDOFJointState, "right_arm/pose_state", "right_flange"),
                                 (Image, "world/spectator/third_person/image_raw", "spectator")):
            node.create_subscription(kind, topic, lambda msg, k=key: last.update({k: msg}), STREAM_QOS)
        moves = [ActionClient(node, Json, f"{arm}/move") for arm in ("left_arm", "right_arm")]
        grasp, release = (ActionClient(node, Json, f"left_gripper/{name}") for name in ("grasp", "release"))
        stop = node.create_client(Trigger, "left_arm/stop")
        graph.until(lambda: all(client.server_is_ready() for client in (*moves, grasp, release)) and stop.service_is_ready())
        # Goals are the devices' only commands.
        assert not node.count_subscribers("left_arm/joint_target") and not node.count_subscribers("left_gripper/target")
        assert graph.wait(.2).success
        graph.until(lambda: all(k in last for k in ("arm", "right", "gripper", "flange", "right_flange", "info", "spectator")))
        # Both arms keep the native joint names; devices disambiguate them.
        assert last["arm"].name == last["right"].name == [f"joint{i}" for i in range(1, 7)]
        assert last["gripper"].name == ["left_gripper"]
        assert (last["info"].width, last["info"].height, last["info"].header.frame_id) == (
            640, 480, "head_camera/base")
        assert last["info"].k[2] == 319.5 and (last["spectator"].width, last["spectator"].height) == (960, 720)
        assert (last["flange"].header.frame_id, list(last["flange"].joint_names)) == ("left_arm/base", ["flange"])

        def raised(key, dz, **fields):
            """The height of a flange lifted dz from where it is, and the move goal that lifts its gripper's TCP, which
            move goals control, by dz."""
            pose = last[key].transforms[0]
            t, q = pose.translation, pose.rotation
            goal = move.tcp(np.array([t.x, t.y, t.z, q.x, q.y, q.z, q.w])) + np.r_[0., 0., dz, 0., 0., 0., 0.]
            return t.z + dz, Json.Goal(request=json.dumps({"pose": goal.tolist(), **fields}))

        # Both arms at once, each in its gear: one wait ends with both.
        heights, goals = zip(raised("flange", .06), raised("right_flange", .04, profile="precision"))
        handles = [execute(graph, move, goal) for move, goal in zip(moves, goals)]
        both = graph.wait(None, 120., goals=handles, limit=3.)
        assert both.success and both.finished == [True, True] and both.waited_s < 1.
        for handle, tolerance in zip(handles, (.03, .005)):
            status, success, text = ended(graph, handle)
            assert (status, success) == (GoalStatus.STATUS_SUCCEEDED, True) and text.startswith("reached: "), text
            result = response(graph, handle)
            assert result["stop_reason"] == "reached" and result["position_error_m"] <= tolerance
        graph.spin(.1)
        for key, height, tolerance in zip(("flange", "right_flange"), heights, (.03, .005)):
            assert abs(last[key].transforms[0].translation.z - height) <= tolerance + 1e-3
        # A grasp closes the empty fingers to their stop, and a release opens them again.
        closing = execute(graph, grasp, Json.Goal(request="{}"))
        assert graph.wait(None, 120., goals=[closing], limit=2.).finished == [True]
        closed = response(graph, closing)
        assert ended(graph, closing)[:2] == (GoalStatus.STATUS_SUCCEEDED, True) and closed["stop_reason"] == "reached"
        assert closed["opening"] < .25  # the finger stop, short of the closed command
        opening = execute(graph, release, Json.Goal(request="{}"))
        assert graph.wait(None, 120., goals=[opening], limit=2.).finished == [True]
        assert response(graph, opening)["opening"] > .95
        image, _ = graph.frame("left_camera", timeout=60.)
        assert image.header.frame_id == "left_camera/base" and (image.width, image.height) == (640, 480)
        assert np.frombuffer(bytes(image.data), np.uint8).std() > 1
        assert not node.count_publishers("left_camera/depth")  # RGB cameras, as upstream's evaluation renders them
        # A goal beyond reach is aborted short of its pose, with the reason: the TCP steps toward it until the arm
        # stops gaining at the edge of its reach (stalled), or until upstream's IK has no next step (unreachable).
        beyond = execute(graph, moves[0], raised("flange", 3.)[1])
        assert graph.wait(None, 120., goals=[beyond]).finished == [True]
        status, success, text = ended(graph, beyond)
        assert (status, success) == (GoalStatus.STATUS_ABORTED, False), text
        assert response(graph, beyond)["stop_reason"] in ("stalled", "unreachable"), text
        assert graph.call(stop, Trigger.Request()).success
        before = seconds(last["spectator"].header.stamp)
        assert graph.wait(.2).success
        graph.until(lambda: seconds(last["spectator"].header.stamp) > before, 60.)
    finally:
        graph.close()
    assert not any(process.is_running() and process.status() != psutil.STATUS_ZOMBIE for process in native)


def test_the_depth_configuration_takes_basic_s_targets_on_topics_and_serves_registered_depth(tmp_path):
    # The depth configuration is basic with RGB-D cameras: one Isaac boot checks both.
    graph = Graph(tmp_path, backend="robodojo", mode="stepped", startup_s=STARTUP_S, configuration="depth")
    node, last = graph.node, {}
    try:
        for topic, key in (("left_arm/joint_state", "arm"), ("left_gripper/joint_state", "gripper")):
            node.create_subscription(JointState, topic, lambda msg, k=key: last.update({k: msg}), STREAM_QOS)
        joint_target = node.create_publisher(JointTrajectory, "left_arm/joint_target", 1)
        gripper_target = node.create_publisher(Float64, "left_gripper/target", 1)
        graph.until(lambda: joint_target.get_subscription_count() and gripper_target.get_subscription_count())
        assert not any("/move/" in name or "/grasp/" in name for name, _ in node.get_topic_names_and_types())
        assert graph.wait(.2).success
        graph.until(lambda: "arm" in last and "gripper" in last)
        target, opened = list(last["arm"].position), last["gripper"].position[0]
        target[0] += .1
        joint_target.publish(JointTrajectory(joint_names=list(last["arm"].name), points=[
            JointTrajectoryPoint(positions=target, time_from_start=Duration(nanosec=500_000_000))]))
        gripper_target.publish(Float64(data=0.))
        graph.spin(.1)
        assert graph.wait(1.).success
        graph.spin(.1)
        assert abs(last["arm"].position[0] - target[0]) < .03 and last["gripper"].position[0] < opened - .5
        image, depth = graph.frame("left_camera", depth=True, timeout=60.)
        assert image.header.frame_id == "left_camera/base" and (image.width, image.height) == (640, 480)
        # Registered depth: same grid, stamp and optical frame; 16UC1 millimetres.
        assert (depth.encoding, depth.width, depth.height, depth.step) == ("16UC1", 640, 480, 1280)
        assert depth.header == image.header
        millimetres = np.frombuffer(bytes(depth.data), np.uint16)
        assert (millimetres > 0).mean() > .99 and 50 < np.median(millimetres) < 2000
    finally:
        graph.close()


def test_the_hexashell_configuration_plans_and_moves_by_its_own_kinematics(tmp_path):
    """In hexashell an arm serves move, home and the plan of a move, a gripper grasp, release and whether it holds
    something; no device takes targets."""
    graph = Graph(tmp_path, backend="robodojo", mode="stepped", startup_s=STARTUP_S, configuration="hexashell")
    node, last = graph.node, {}
    try:
        for kind, topic, key in ((MultiDOFJointState, "left_arm/pose_state", "flange"),
                                 (JointState, "left_gripper/joint_state", "gripper"),
                                 (Bool, "left_gripper/grasped", "grasped")):
            node.create_subscription(kind, topic, lambda msg, k=key: last.update({k: msg}), STREAM_QOS)
        actions = {name: ActionClient(node, Json, name) for name in (
            "left_arm/move", "left_arm/home", "right_arm/move", "left_gripper/grasp", "left_gripper/release")}
        plan = node.create_client(JsonService, "left_arm/plan")
        targets = [node.create_publisher(JointTrajectory, "left_arm/joint_target", 1),
                   node.create_publisher(Float64, "left_gripper/target", 1)]
        graph.until(lambda: all(client.server_is_ready() for client in actions.values()) and plan.service_is_ready(), 60.)
        assert graph.wait(.04).success
        graph.until(lambda: all(k in last for k in ("flange", "gripper", "grasped")))
        assert not any(target.get_subscription_count() for target in targets) and last["grasped"].data is False

        def run(name, goal, limit=20.):
            handle = execute(graph, actions[name], Json.Goal(request=json.dumps(goal)))
            assert graph.wait(None, 300., goals=[handle], limit=limit).finished == [True], name
            status, success, text = ended(graph, handle)
            graph.spin(.1)
            return status, text, response(graph, handle)

        def asked(request):
            reply = graph.call(plan, JsonService.Request(request=json.dumps(request)), 60.)
            assert reply.success, reply.message
            return json.loads(reply.response)
        # The TCP, 0.15 m along the flange's x, lifted 5 cm in the arm's base.
        flange = last["flange"].transforms[0]
        tcp = move.tcp(np.array([flange.translation.x, flange.translation.y, flange.translation.z,
                                 flange.rotation.x, flange.rotation.y, flange.rotation.z, flange.rotation.w]))
        goal = [float(v) for v in (tcp[0], tcp[1], tcp[2] + .05, *tcp[3:])]
        time_before = graph.now().time_s
        planned = asked({"pose": goal})
        assert planned["reachable"] and planned["path"] == "line" and planned["pose"] == pytest.approx(goal, abs=3e-3)
        beyond = asked({"pose": [goal[0] + 1., *goal[1:]]})
        assert not beyond["reachable"] and "reach" in beyond["reason"]
        assert not graph.call(plan, JsonService.Request(request=json.dumps({"pose": [0, 0]})), 60.).success
        assert graph.now().time_s == time_before  # a plan takes no world time
        status, text, lifted = run("left_arm/move", {"pose": goal})
        assert status == GoalStatus.STATUS_SUCCEEDED and lifted["stop_reason"] == "reached", text
        assert lifted["steps"] <= planned["steps"] + 8 and lifted["position_error_m"] < .01 and lifted["lag_m"] < .005
        graph.spin(.1)
        assert abs(last["flange"].transforms[0].translation.z - flange.translation.z - .05) < .01
        status, text, refused = run("left_arm/move", {"pose": [goal[0] + 1., *goal[1:]]})
        assert status == GoalStatus.STATUS_ABORTED and refused["stop_reason"] == "unreachable" and refused["steps"] == 0
        # The empty fingers close fully: nothing held; they open again.
        status, _, closed = run("left_gripper/grasp", {})
        assert status == GoalStatus.STATUS_SUCCEEDED and not closed["holding"] and closed["reading"] < .05
        assert run("left_gripper/release", {})[2]["reading"] > .9
        status, _, homed = run("left_arm/home", {})
        assert status == GoalStatus.STATUS_SUCCEEDED and homed["position_error_m"] < .01
    finally:
        graph.close()
