"""Panda flange pose targets in the arm base, executed as native OSC deltas."""
import numpy as np
from scipy.spatial.transform import Rotation

CONTROLLER = "OSC_POSE"
TIP = "flange"
OSC = ("An operational-space controller tracks it, by at most 5 cm and 0.5 rad per axis every 0.05 s, and may "
       "stop short of a pose.")


def profile(rigs, arm):
    """The arm in the osc configuration: flange pose targets that upstream's OSC_POSE executes."""
    pose = rigs.joint("arm", "", list(arm["home"]), list(arm["home"].values()), arm["frames"]["base"],
                      tip="flange", pose=OSC)["operations"]
    operations = {name: value for name, value in arm["operations"].items() if name != "joint_target"}
    return {**arm, "operations": {**operations, **{name: pose[name] for name in ("stop", "pose_target", "pose_state")}},
            "description": "Franka Panda seven-joint arm, commanded by the pose of its flange."}


def matrix(pose):
    """[x, y, z, qx, qy, qz, qw] as a float64 4x4 transform."""
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = Rotation.from_quat(pose[3:]).as_matrix(), pose[:3]
    return result


def initialize(sim, steps):
    # Upstream's evaluation start (libero/lifelong/metric.py): idle OSC actions from the loaded state.
    for _ in range(steps):
        sim.env.step(np.zeros(7))
    sim.env.sim.forward()


def advance(sim, action, pose, direction):
    return sim.env.step(np.r_[delta(sim, pose), direction])


def delta(sim, pose):
    """The OSC_POSE action that reaches a flange pose in the arm base: upstream's delta of the grip site from
    where it is now, as its policies send; zero, upstream's idle, while the arm has had no command."""
    if pose is None:
        return np.zeros(6)
    controller = sim.robot.controller
    controller.update()  # the state set_goal reads next
    goal = sim._base @ matrix(pose) @ sim._grip
    error = np.r_[goal[:3, 3] - controller.ee_pos,
                  Rotation.from_matrix(goal[:3, :3] @ controller.ee_ori_mat.T).as_rotvec()]
    # The inverse of the controller's scale_action, whose clip is upstream's per-step limit.
    low, high, out_low, out_high = (controller.input_min, controller.input_max,
                                    controller.output_min, controller.output_max)
    return (error - (out_high + out_low) / 2) * (high - low) / (out_high - out_low) + (high + low) / 2
