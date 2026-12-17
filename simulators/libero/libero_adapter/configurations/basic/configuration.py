"""Absolute Panda joint targets using the native joint position controller."""
import numpy as np

CONTROLLER = "JOINT_POSITION"
TIP = None


def initialize(sim, steps):
    sim.robot.controller.update(force=True)
    sim.robot.controller.reset_goal()
    low, high = sim.model.actuator_ctrlrange[sim.robot._ref_joint_gripper_actuator_indexes].T
    fingers = sim.data.qpos[sim.robot._ref_gripper_joint_pos_indexes]
    sim.robot.gripper.current_action = np.clip(2 * (fingers - low) / (high - low) - 1, -1, 1)
    initial = sim.state()[0]
    for _ in range(steps):
        sim._advance(initial)


def advance(sim, action, pose, direction):
    controller = sim.robot.controller
    controller.set_goal(np.zeros(7), set_qpos=action[:7])
    # Suppress only the policy goal update; preserve native torque,
    # gripper, reward, observable and task hooks on every substep.
    previous = controller.__dict__.get('set_goal')
    controller.set_goal = lambda _action: None
    try:
        return sim.env.step(np.r_[np.zeros(7), direction])
    finally:
        if previous is None:
            del controller.set_goal
        else:
            controller.set_goal = previous
