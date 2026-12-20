"""RoboDojo control acceptance: both ARX X5 arms, a gripper cycle and an RGB head-camera frame.

By default, the basic configuration, the devices take upstream's joint and grip targets on topics, the shared
demo's commands. HexaShell accepts TCP poses and gripper actions. Visual takes relative moves."""
import json

import numpy as np
from action_msgs.msg import GoalStatus
from custom_interfaces.action import Json
from custom_interfaces.srv import Wait
from rclpy.action import ActionClient
from sensor_msgs.msg import MultiDOFJointState

from robodojo_adapter import move
from kinex_sim_runtime import dual_arm_demo
from kinex_sim_runtime.devices import STREAM_QOS

LIFTS = (.05, .04)  # the left and right TCPs' lifts in metres, clear of the scene
SIDES = ("left", "right")


class GoalDemo(dual_arm_demo.ControlDemo):
    """Exercise the actions or target topics served by the selected configuration."""

    def run(self):
        self.wait(self.ready, timeout=900)
        if self.goals:
            self.wait(lambda: self.world.client.service_is_ready()
                      and all(f"{side}_flange" in self.last for side in SIDES))
            if not self.count_publishers("left_arm/joint_state"):
                return self.visual()
        return super().run()

    def visual(self):
        def act(client, goal):
            reply = self.send(client, goal).get_result_async()
            wait = self.world.client.call_async(Wait.Request(seconds=float("inf")))
            self.wait(wait.done)
            self.wait(reply.done)
            result = reply.result().result
            if not wait.result().success or not result.success:
                raise AssertionError(f"{wait.result().message} {result.message}")
            image, _ = self.frame()
            if image.encoding != "rgb8" or not image.data:
                raise AssertionError("missing RGB image after action")
            return json.loads(result.response)

        lifts = {side: act(self.moves[side], {"delta_m": [0, 0, .03]}) for side in SIDES}
        closed = act(self.grips["grasp"], {})
        opened = act(self.grips["release"], {})
        if opened["reading"] - closed["reading"] < .5:
            raise AssertionError("the right gripper did not reopen")
        print(json.dumps({"result": "PASS", "lifts": lifts, "closed": closed, "opened": opened}), flush=True)

    def arms(self):
        super().arms()  # joint states, and the joint targets of basic, the default
        for side in SIDES:
            self.create_subscription(MultiDOFJointState, f"{side}_arm/pose_state",
                                     lambda msg, d=f"{side}_flange": self.last.update({d: msg}), STREAM_QOS)
        self.moves = {side: ActionClient(self, Json, f"{side}_arm/move") for side in SIDES}
        self.grips = {name: ActionClient(self, Json, f"right_gripper/{name}") for name in ("grasp", "release")}
        self.goals = None  # whether the world serves goals rather than targets; None until it serves either

    def ready(self):
        if self.goals is None:
            if all(client.server_is_ready() for client in (*self.moves.values(), *self.grips.values())):
                self.goals = True
                self.tolerance, self.offsets = .01, LIFTS  # metres of TCP position
                self.commands = "arm move goals, {effector} grasp and release, goal rejection"
            elif super().ready():
                self.goals = False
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
        return move.tcp(np.array([t.x, t.y, t.z, q.x, q.y, q.z, q.w])).tolist()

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
        handle = self.send(self.moves[side], {"pose": self.positions(side), "path": "invalid"})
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
    dual_arm_demo.main("robodojo_control_demo", "head_camera", depth=False, demo=GoalDemo)


if __name__ == "__main__":
    main()
