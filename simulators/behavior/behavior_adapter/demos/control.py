"""Finite ROS-only exercise of the R1Pro base, torso, arms, grippers and head camera; not a task policy."""
import json

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64
from trajectory_msgs.msg import JointTrajectory

from kinex_sim_runtime import demo

JOINTS = ("torso", "left_arm", "right_arm")
GRIPPERS = ("left_gripper", "right_gripper")


class ControlDemo(demo.Demo):
    def __init__(self):
        super().__init__("behavior_control_demo")
        for device in (*JOINTS, *GRIPPERS):
            self.watch(device, f"{device}/joint_state")
        self.watch("base", "base/odometry", Odometry)
        self.joints = {d: self.create_publisher(JointTrajectory, f"{d}/joint_target", 1) for d in JOINTS}
        self.grippers = {d: self.create_publisher(Float64, f"{d}/target", 1) for d in GRIPPERS}
        self.velocity = self.create_publisher(Twist, "base/velocity", 1)

    def run(self):
        self.wait(lambda: all(p.get_subscription_count() for p in (
            *self.joints.values(), *self.grippers.values(), self.velocity)), timeout=900)
        self.advance(.2)
        self.wait(lambda: all(k in self.last for k in (*JOINTS, *GRIPPERS, "base")))
        errors = {device: self.swing(publisher, device, .1) for device, publisher in self.joints.items()}
        if max(errors.values()) > .05:
            raise AssertionError(f"joint targets were not reached: {errors}")
        closed, opened = ([self.grip(publisher, device, target) for device, publisher in self.grippers.items()]
                          for target in (-1., 1.))
        if max(closed) > -.8 or min(opened) < .8:
            raise AssertionError(f"grippers did not close and open: {closed=}, {opened=}")
        turned = self.turn(self.velocity)
        image = self.frame("head_camera")
        print(json.dumps({"result": "PASS", "joint_errors_rad": errors,
                          "grippers": {"closed": closed, "opened": opened},
                          "base_odometry_qz": turned, "head_image_size": [image.width, image.height]}), flush=True)


def main():
    demo.run(ControlDemo)


if __name__ == "__main__":
    main()
