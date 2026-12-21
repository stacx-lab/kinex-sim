"""RoboTwin control acceptance: both ARX5 arms, a gripper cycle and an RGB-D head-camera frame.

By default, the basic configuration, the devices take upstream's joint and grip targets on topics, the shared
demo's commands. With --config goal they also take goals, which the demo then runs: each arm's move takes its
gripper's TCP to a pose, and the right gripper grasps and releases."""
import json
import time

import numpy as np
from action_msgs.msg import GoalStatus
from custom_interfaces.action import Json
from rclpy.action import ActionClient
from sensor_msgs.msg import MultiDOFJointState

from robotwin_adapter.configurations.goal import mover
from kinex_sim_runtime import dual_arm_demo
from kinex_sim_runtime.devices import STREAM_QOS

LIFTS = (.05, .04)  # the left and right TCPs' lifts in metres, clear of the scene
SIDES = ("left", "right")
# The goal configuration serves goals beside the targets: once the targets are served, how long (s) the demo waits for
# the goals' servers before it runs the targets.
SERVERS_S = 5.


class GoalDemo(dual_arm_demo.ControlDemo):
    """The shared demo by goals where the world serves them: TCP poses in <arm>/base, and the gripper's grasp and
    release. A goal the backend refuses ends aborted as invalid and leaves the arm as it was."""

    def arms(self):
        super().arms()  # joint states, and the joint targets of basic, the default
        for side in SIDES:
            self.create_subscription(MultiDOFJointState, f"{side}_arm/pose_state",
                                     lambda msg, d=f"{side}_flange": self.last.update({d: msg}), STREAM_QOS)
        self.moves = {side: ActionClient(self, Json, f"{side}_arm/move") for side in SIDES}
        self.grips = {name: ActionClient(self, Json, f"right_gripper/{name}") for name in ("grasp", "release")}
        self.goals = None  # whether the demo runs goals, which the world serves; None until it serves goals or targets
        self.served = None  # when the world was first seen serving the targets

    def ready(self):
        if self.goals is None:
            if all(client.server_is_ready() for client in (*self.moves.values(), *self.grips.values())):
                self.goals = True
                self.tolerance, self.offsets = .01, LIFTS  # metres of TCP position
                self.commands = "arm move goals, {effector} grasp and release, goal rejection"
            elif super().ready():
                self.served = self.served or time.monotonic()
                self.goals = False if time.monotonic() - self.served > SERVERS_S else None
        return self.goals is not None

    def send(self, client, goal):
        """Send a goal and return its handle once the world has accepted it."""
        sent = client.send_goal_async(Json.Goal(request=json.dumps(goal)))
        self.wait(sent.done)
        if not sent.result().accepted:
            raise AssertionError(f"the world did not accept the goal {goal}")
        return sent.result()

    def positions(self, side):
        if not self.goals:
            return super().positions(side)
        self.wait(lambda: f"{side}_flange" in self.last)
        pose = self.last[f"{side}_flange"].transforms[0]
        t, q = pose.translation, pose.rotation
        return mover.tcp(np.array([t.x, t.y, t.z, q.x, q.y, q.z, q.w])).tolist()

    def target(self, side, positions):
        if not self.goals:
            return super().target(side, positions)
        self.send(self.moves[side], {"pose": list(positions)})

    def moved(self, side, start, offset):
        if not self.goals:
            return super().moved(side, start, offset)
        return [*start[:2], start[2] + offset, *start[3:]]  # the TCP lifted offset metres in its arm's base

    def error(self, side, goal):
        if not self.goals:
            return super().error(side, goal)
        return float(np.linalg.norm(np.subtract(self.positions(side)[:3], goal[:3])))

    def reject(self, side):
        if not self.goals:
            return super().reject(side)
        handle = self.send(self.moves[side], {"pose": self.positions(side), "contact": "yes"})
        self.world.wait(0.17)
        reply = handle.get_result_async()
        self.wait(reply.done)
        result = json.loads(reply.result().result.response)
        if reply.result().status != GoalStatus.STATUS_ABORTED or result.get("stop_reason") != "invalid":
            raise AssertionError(f"an invalid move goal was not refused: {result}")

    def grip(self, opening):
        if not self.goals:
            return super().grip(opening)
        if opening < .5:
            self.send(self.grips["grasp"], {})
        else:
            self.send(self.grips["release"], {"opening": float(opening)})


def main():
    dual_arm_demo.main("robotwin_control_demo", "head_camera", demo=GoalDemo)


if __name__ == "__main__":
    main()
