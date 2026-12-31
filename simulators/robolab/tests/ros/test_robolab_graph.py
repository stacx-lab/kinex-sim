"""Exercise both DROID control surfaces across the ROS/native worker boundary."""
import copy

from builtin_interfaces.msg import Duration
import pytest
from sensor_msgs.msg import JointState, MultiDOFJointState
from std_msgs.msg import Float64
from std_srvs.srv import Trigger
from trajectory_msgs.msg import (JointTrajectory, JointTrajectoryPoint, MultiDOFJointTrajectory,
                                 MultiDOFJointTrajectoryPoint)

from kinex_sim_runtime.devices import STREAM_QOS
from tests.ros.support import Graph


@pytest.mark.parametrize("configuration", ["basic", "abs_ik"])
def test_droid_graph(tmp_path, configuration):
    graph = Graph(tmp_path, backend="robolab", configuration=configuration, startup_s=600.,
                  scene={"instruction_type": ["default"]})
    node, last = graph.node, {}
    try:
        for key in ("arm", "gripper"):
            node.create_subscription(JointState, f"{key}/joint_state",
                                     lambda msg, k=key: last.update({k: msg}), STREAM_QOS)
        node.create_subscription(MultiDOFJointState, "arm/pose_state",
                                 lambda msg: last.update(pose=msg), STREAM_QOS)
        joint = node.create_publisher(JointTrajectory, "arm/joint_target", 1)
        pose = node.create_publisher(MultiDOFJointTrajectory, "arm/pose_target", 1)
        finger = node.create_publisher(Float64, "gripper/target", 1)
        stop = node.create_client(Trigger, "arm/stop")
        ik = configuration == "abs_ik"
        graph.until(lambda: (pose if ik else joint).get_subscription_count()
                    and finger.get_subscription_count() and stop.service_is_ready())
        assert graph.wait(.2, timeout=90.).success
        graph.until(lambda: "arm" in last and "gripper" in last and (not ik or "pose" in last))
        assert not (joint if ik else pose).get_subscription_count()
        assert last["arm"].name == [f"panda_joint{i}" for i in range(1, 8)]
        assert last["gripper"].name == ["finger_joint"]
        duration = Duration(nanosec=500_000_000)
        if ik:
            target = copy.deepcopy(last["pose"].transforms[0])
            target.translation.z += .025
            msg = MultiDOFJointTrajectory(joint_names=["flange"], points=[
                MultiDOFJointTrajectoryPoint(transforms=[target], time_from_start=duration)])
            msg.header.frame_id = "arm/base"
            pose.publish(msg)
        else:
            goal = list(last["arm"].position)
            goal[0] += .08
            joint.publish(JointTrajectory(joint_names=last["arm"].name, points=[
                JointTrajectoryPoint(positions=goal, time_from_start=duration)]))
        finger.publish(Float64(data=1.))
        graph.spin(.1)
        assert graph.wait(1., timeout=90.).success
        graph.spin(.1)
        assert last["gripper"].position[0] > .5
        if ik:
            assert abs(last["pose"].transforms[0].translation.z - target.translation.z) < .01
        else:
            assert abs(last["arm"].position[0] - goal[0]) < .04
        assert graph.call(stop, Trigger.Request()).success
        for name in ("left_camera", "right_camera", "wrist_camera"):
            image, _ = graph.frame(name)
            assert (image.width, image.height, image.encoding) == (1280, 720, "rgb8")
            assert image.header.frame_id == f"{name}/base"
    finally:
        graph.close()
