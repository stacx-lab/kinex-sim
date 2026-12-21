"""The goal configuration: the arms' move and the grippers' grasp and release goals beside basic's joint and grip
targets (mover), and joint trajectories followed with their velocity.

An arm's move solves its gripper's TCP pose once by inverse kinematics on the kinematic model of upstream's own
planner, then runs a joint-space path there on the same drive targets; a gripper's grasp and release run its fingers
until they stop. A device takes its latest goal or target. A joint trajectory on the topics is followed with its
velocity: each frame's drive targets run along it over the substeps, as upstream ran its demonstrations.
"""
import hashlib
import math

import numpy as np

from kinex_sim.core import Action, ActionLayout, CommandGroup
from kinex_sim.core.actions import ActionExecutor, Refused, finished, running

from ..basic.configuration import SIDES, SUBSTEPS, pose_matrix, wxyz
from . import mover

# Upstream's link names of each arm: <prefix>_base_link, the arm's base, to <prefix>_link6, its flange.
PREFIX = {"left": "fl", "right": "fr"}
# An arm's tip, which pose_state reports, is its flange, <prefix>_link6: upstream's move_group, the link its planners
# solve. Its goals move the gripper's TCP (mover.TCP).
TIP = "flange"
# The devices' goals are free-form: each action's profile description states its objects.
JSON = "custom_interfaces/action/Json"
ACTIONS = tuple(Action(f"{side}_{part}", name, JSON) for side in SIDES
                for part, name in (("arm", "move"), ("gripper", "grasp"), ("gripper", "release")))
# A move goal's IK is the search of Kinex's kinex.common.kinematics, which the mover device ran, on the planner model:
# Levenberg-Marquardt whose damping starts at MOVER_IK_DAMPING, falls threefold after a step that lowers the residual
# and rises fourfold after one that does not (that step is rejected), each joint moving at most MOVER_IK_STEP_RAD a
# step (Kinex's 5% of a joint's range: the rig URDF's placeholder +/-10 rad), MOVER_IK_STEPS steps an attempt;
# MOVER_IK_ATTEMPTS attempts, from the start and from starts perturbed by up to MOVER_IK_SPREAD_RAD on every joint,
# deterministic per pose; a pose solves within MOVER_IK_TOLERANCE (m, rad), and the solution nearest the start wins.
# Kinex bounds the search by time (0.1 s), this port by steps, so that a solve does not depend on load.
MOVER_IK_STEPS, MOVER_IK_DAMPING, MOVER_IK_STEP_RAD, MOVER_IK_TOLERANCE = 200, .01, 1., (1e-4, 1e-3)
MOVER_IK_ATTEMPTS, MOVER_IK_SPREAD_RAD = 5, .35


def index(sim):
    """After basic's index: the arms also report their flanges' measured poses, and their goals solve on upstream's
    planner model; the grippers' reachable openings bound their goals."""
    robot = sim.env.robot
    sim._links, sim._kinematics, sim._spans = {}, {}, {}
    groups = []
    for group in sim.layout.groups:
        side = group.name.removesuffix("_arm")
        if side in SIDES and group.name.endswith("_arm"):
            group = CommandGroup(group.name, group.indices, group.lower, group.upper, tip=TIP, joint_targets=True)
            entity = getattr(robot, f"{side}_entity")
            sim._links[side] = tuple(entity.find_link_by_name(f"{PREFIX[side]}_{link}")
                                     for link in ("base_link", "link6"))
            # The kinematic model of upstream's planner for this arm, whose joints follow the articulation's.
            planner = getattr(robot, f"{side}_mplib_planner").planner
            sim._kinematics[side] = (planner.pinocchio_model, planner.link_name_2_idx[planner.move_group])
            # The openings the fingers can reach: a closed command lies past the finger stop.
            _, finger, lower, upper = sim._grippers[side]
            stops = np.array(entity.get_active_joints()[finger].get_limits()[0], dtype=float)
            sim._spans[f"{side}_gripper"] = np.clip((stops - lower) / (upper - lower), 0., 1.)
        groups.append(group)
    sim.layout = ActionLayout(sim.layout.joint_names, tuple(groups))


def apply_targets(sim, action, rates=None):
    """Basic's frame targets, but a joint trajectory on an arm's topic (rates: its velocity over this step, by arm
    group, as kinex-sim's world gives a backend that follows trajectories) is followed as a trajectory controller does,
    and as upstream ran its demonstrations: the drive targets run along it over the substeps with its velocity. A
    frame's target alone, with zero velocity, lags a moving trajectory. An arm under a goal takes the
    goal's targets as frames."""
    robot = sim.env.robot
    driven = set(sim.executor.commands()) if sim.executor is not None else set()
    grips, paths = {}, {}
    for side, offset in zip(SIDES, (0, 7)):
        joints, rate = action[offset:offset + 6], (rates or {}).get(f"{side}_arm")
        if rate is not None and f"{side}_arm" not in driven:
            paths[side] = (joints - np.asarray(rate) * sim.period, joints, np.asarray(rate))
        else:
            robot.set_arm_joints(joints, np.zeros(6), side)
        grips[side] = action[offset + 6]
    for substep in range(1, SUBSTEPS + 1):
        for side in SIDES:
            if side in paths:
                start, end, rate = paths[side]
                robot.set_arm_joints(start + (end - start) * substep / SUBSTEPS, rate, side)
            # Native saturation and per-call rate limit of the normalized setter.
            robot.set_gripper(grips[side], side)
        sim.env.scene.step()
        sim.success = bool(sim.env.check_success()) or sim.success


def joints(sim, group):
    """An arm's measured joints."""
    entity, indexes = sim._arms[group.removesuffix("_arm")]
    return np.asarray(entity.get_qpos(), dtype=float)[indexes]


def opening(sim, group):
    """A gripper's measured opening, as its grip joint states it."""
    entity, finger, lower, upper = sim._grippers[group.removesuffix("_gripper")]
    return float((entity.get_qpos()[finger] - lower) / (upper - lower))


def tip_pose(sim, group):
    """The measured flange (<prefix>_link6) pose in <arm>/base, [x, y, z, qx, qy, qz, qw]."""
    base, flange = (pose_matrix(link.get_entity_pose()) for link in sim._links[group.removesuffix("_arm")])
    relative = np.linalg.inv(base) @ flange
    w, x, y, z = wxyz(relative[:3, :3])
    return np.r_[relative[:3, 3], x, y, z, w]


def tcp_pose(sim, group):
    """The measured pose of the arm's gripper's TCP in <arm>/base, which the arm's goals move."""
    return mover.tcp(tip_pose(sim, group))


def root_target(sim, side, flange):
    """A flange pose in <arm>/base as a 4x4 transform in the articulation's root, the planner model's frame."""
    entity = sim._arms[side][0]
    x, y, z, w = flange[3:] / np.linalg.norm(flange[3:])
    relative = np.eye(4)
    relative[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    relative[:3, 3] = flange[:3]
    return np.linalg.inv(pose_matrix(entity.get_pose())) @ pose_matrix(sim._links[side][0].get_entity_pose()) @ relative


def mover_ik(sim, side, target, kind, start, measured):
    """Arm joints for a flange target (4x4 in the model's root) by Kinex's IK search from start: the exact pose, the
    hand's approach axis aligned with the pose's and the roll about it free (free roll, Kinex's free_axis), or the
    TCP's position alone. None unless an attempt converges and puts the TCP within mover.REACH_M of the pose's; each
    joint a whole turn nearest the measured one."""
    model, link = sim._kinematics[side]
    entity, indexes = sim._arms[side]
    full = np.asarray(entity.get_qpos(), dtype=float).copy()
    tool, axis = mover.TCP, np.array([1., 0., 0.])
    want = target[:3, :3] @ tool + target[:3, 3]  # the TCP's position

    def system(joints):
        """The Jacobian rows, the residual and the position and rotation errors at the arm joints."""
        full[indexes] = joints
        model.compute_forward_kinematics(full)
        frame = model.get_link_pose(link)
        w, x, y, z = np.asarray(frame.q, dtype=float)
        rotation = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                             [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                             [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        position = np.asarray(frame.p, dtype=float)
        # The planner model's link Jacobian is pinocchio's WORLD one: its linear rows are the velocity of the link's
        # point at the root's origin, so a point p of the link moves with them less p x the angular rows.
        jacobian = np.asarray(model.compute_single_link_jacobian(full, link, False), dtype=float)[:, indexes]

        def moving(point):
            return jacobian[:3] - np.array([[0., -point[2], point[1]], [point[2], 0., -point[0]],
                                            [-point[1], point[0], 0.]]) @ jacobian[3:]

        if kind == "position":  # the TCP, off the flange, on the pose's position
            lever = rotation @ tool
            error = want - (position + lever)
            return moving(position + lever), error, float(np.linalg.norm(error)), 0.
        if kind == "free roll":  # Kinex's axis_error: the turn bringing the hand's axis onto the pose's
            have, aim = rotation @ axis, target[:3, :3] @ axis
            normal = np.cross(have, aim)
            sine, cosine = float(np.linalg.norm(normal)), float(have @ aim)
            if sine > 1e-12:
                angular = normal * math.atan2(sine, cosine) / sine
            elif cosine > 0:
                angular = np.zeros(3)
            else:
                other = np.cross(have, [1., 0., 0.] if abs(have[0]) < .9 else [0., 1., 0.])
                angular = other * math.pi / np.linalg.norm(other)
        else:
            turn = target[:3, :3] @ rotation.T
            angle = math.acos(max(-1., min(1., (np.trace(turn) - 1) / 2)))
            angular = np.zeros(3) if angle < 1e-9 else angle / (2 * math.sin(angle)) * np.array(
                [turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0], turn[1, 0] - turn[0, 1]])
        linear = target[:3, 3] - position
        return (np.r_[moving(position), jacobian[3:]], np.r_[linear, angular], float(np.linalg.norm(linear)),
                float(np.linalg.norm(angular)))

    def attempt(joints):
        """Kinex's Levenberg-Marquardt from joints: the converged joints, or None."""
        rows, residual, position, rotation = system(joints)
        cost, damping = float(residual @ residual), MOVER_IK_DAMPING
        for _ in range(MOVER_IK_STEPS):
            if position <= MOVER_IK_TOLERANCE[0] and rotation <= MOVER_IK_TOLERANCE[1]:
                return joints
            delta = np.linalg.solve(rows.T @ rows + damping ** 2 * np.eye(len(joints)), rows.T @ residual)
            trial = joints + delta / max(1., float(np.abs(delta).max()) / MOVER_IK_STEP_RAD)
            trial_system = system(trial)
            trial_cost = float(trial_system[1] @ trial_system[1])
            if trial_cost < cost:
                joints, (rows, residual, position, rotation), cost = trial, trial_system, trial_cost
                damping = max(damping / 3, 1e-6)
            else:
                damping = min(damping * 4, 10.)
        return None

    start = np.asarray(start, dtype=float)
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(
        np.r_[target.ravel(), start].tobytes() + kind.encode()).digest()[:8], "little"))
    best = None
    for seed in (start, *(start + rng.uniform(-MOVER_IK_SPREAD_RAD, MOVER_IK_SPREAD_RAD, len(start))
                          for _ in range(MOVER_IK_ATTEMPTS - 1))):
        solution = attempt(seed.copy())
        if solution is None:
            continue
        solution = solution + 2 * np.pi * np.round((start - solution) / (2 * np.pi))  # nearest the start, as Kinex's
        distance = float(np.sum(((solution - start) / 20.) ** 2))
        if best is None or distance < best[0]:
            best = (distance, solution)
    if best is None:
        return None
    solution = best[1]
    system(solution)
    frame = model.get_link_pose(link)
    w, x, y, z = np.asarray(frame.q, dtype=float)
    rotation = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    if float(np.linalg.norm(np.asarray(frame.p) + rotation @ tool - want)) > mover.REACH_M:
        return None
    return solution + 2 * np.pi * np.round((measured - solution) / (2 * np.pi))


class GoalActions(ActionExecutor):
    """The goal configuration's goals: an arm's move (mover.JointMove) and a gripper's grasp or release (mover.Grip),
    each judged by what it measures after a step, or before the first: an arm's joints and TCP pose or a gripper's
    opening. The measures and the solve are methods, so that a test can stand in for the scene."""

    def joints(self, group):
        return joints(self.sim, group)

    def opening(self, group):
        return opening(self.sim, group)

    def tcp_pose(self, group):
        return tcp_pose(self.sim, group)

    def target(self, side, flange):
        return root_target(self.sim, side, flange)

    def solve(self, side, target, kind, start, measured):
        return mover_ik(self.sim, side, target, kind, start, measured)

    def move(self, group, goal):
        """A move goal (mover.JointMove): one solve of the pose, then a joint path from the measured joints. Refused,
        moving nothing, when no posture reaches the pose."""
        pose, arrive, contact = mover.parse(goal)
        side = group.removesuffix("_arm")
        measured = self.joints(group)
        target = self.target(side, mover.flange(pose))
        solution, kind, start = mover.choose(lambda kind, seed: self.solve(side, target, kind, seed, measured),
                                            measured, np.zeros(6), side)
        if solution is None:
            message = f"unreachable: no arm posture puts the TCP within {mover.REACH_M:g} m of the pose"
            raise Refused(message, result={"stop_reason": "unreachable",
                                           "pose": [float(v) for v in self.tcp_pose(group)], "message": message})
        return mover.JointMove(pose, arrive, mover.quintic(measured, solution, self.sim.period), kind, start, contact)

    def prepare(self, operation, goal):
        group, name = operation.split("/")
        active = self.move(group, goal) if name == "move" else mover.grip(name, goal, self.sim._spans[group])
        # A gripper's grasp and release command the same fingers: the newer goal ends the other.
        self.replace_group(group)
        return active

    def advance(self, operation, active, **observations):
        group = operation.partition("/")[0]
        if isinstance(active, mover.JointMove):
            reason = active.observe(self.joints(group), self.tcp_pose(group))
        else:
            reason = active.observe(self.opening(group))
        if reason is None:
            return running({group: active.command}, active.feedback())
        return self._finish(group, active, reason)

    def interrupt(self, operation, active, reason):
        return self._finish(operation.partition("/")[0], active, "ended", reason)

    def _finish(self, group, active, reason, text=None):
        """An arm holds its solution if the move succeeded, else where it is; a gripper keeps its goal's command, as a
        grip does."""
        done = active.succeeded(reason)
        held = active.command if done or not group.endswith("_arm") else self.joints(group)
        return finished(done, {group: held}, active.result(reason, text))
