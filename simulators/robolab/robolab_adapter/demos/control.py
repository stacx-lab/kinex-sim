"""A small DROID motion, gripper toggle and RGB check through ROS alone."""
import copy
import json

from builtin_interfaces.msg import Duration
from sensor_msgs.msg import MultiDOFJointState
from std_msgs.msg import Float64
from trajectory_msgs.msg import JointTrajectory, MultiDOFJointTrajectory, MultiDOFJointTrajectoryPoint

from kinex_sim_runtime import demo


class ControlDemo(demo.Demo):
    def __init__(self):
        super().__init__("robolab_control_demo")
        for name in ("arm", "gripper"):
            self.watch(name, f"{name}/joint_state")
        self.watch("pose", "arm/pose_state", MultiDOFJointState)
        self.joint = self.create_publisher(JointTrajectory, "arm/joint_target", 1)
        self.pose = self.create_publisher(MultiDOFJointTrajectory, "arm/pose_target", 1)
        self.finger = self.create_publisher(Float64, "gripper/target", 1)

    def run(self):
        self.wait(lambda: self.finger.get_subscription_count() and (
            self.pose.get_subscription_count() or self.joint.get_subscription_count()), timeout=300.)
        self.advance(.2)
        self.wait(lambda: "arm" in self.last and "gripper" in self.last)
        if self.pose.get_subscription_count():
            self.wait(lambda: "pose" in self.last)
            goal = copy.deepcopy(self.last["pose"].transforms[0])
            goal.translation.z += .025
            message = MultiDOFJointTrajectory(joint_names=["flange"], points=[
                MultiDOFJointTrajectoryPoint(transforms=[goal], time_from_start=Duration(sec=1))])
            message.header.frame_id = "arm/base"
            self.pose.publish(message)
            self.spin()
            self.advance(1.4)
            error = abs(self.last["pose"].transforms[0].translation.z - goal.translation.z)
            if error > .01:
                raise AssertionError(f"Flange height error {error} m")
        else:
            error = self.swing(self.joint, "arm", .08)
            if error > .04:
                raise AssertionError(f"Joint position error {error} rad")
        closed, opened = [self.grip({"gripper": self.finger}, target)[0] for target in (1., 0.)]
        if closed < opened + .25:
            raise AssertionError(f"Gripper did not toggle: {closed=}, {opened=}")
        for camera in ("left_camera", "right_camera", "wrist_camera"):
            self.frame(camera, depth=False)
        print(json.dumps({"result": "PASS", "arm_error": error, "closed": closed, "opened": opened}),
              flush=True)


def main():
    demo.run(ControlDemo)


if __name__ == "__main__":
    main()
