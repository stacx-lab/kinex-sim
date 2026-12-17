"""The hexashell configuration's goals for the two X5 arms and their grippers: an arm's move and home, a gripper's
grasp and release, and the plan an arm's move would take, asked without moving.

Ported from HexaShell's RoboDojo driver (hexashell/motion/driver.py of https://github.com/HexaFuture/HexaShell,
Apache License 2.0), with its constants, rewritten to advance one control step at a time: each goal is a generator
that yields before every step and returns its result, where HexaShell's loops stepped the simulator themselves.
NumPy only. A goal and its result are the objects of the Json action; poses are [x, y, z, qx, qy, qz, qw] of
<side>_gripper/tcp in <side>_arm/base.

Every step carries joint targets for both arms and an opening for both grippers. An arm that is not moving holds
its last joint target, and each gripper keeps receiving the last opening asked for, so a closed gripper keeps
squeezing what it holds. A gripper's reading is the opening it was last given, which stays within a fifth of its
range of the fingers: fingers stopped on something read wider than closed.
"""
import numpy as np

from kinex_sim.core.actions import ActionExecutor, Refused, finished, running

from ..model import SIDES
from . import kinematics as H
from .parameters import (
    CLOSED,
    JAMMED,
    OTHER_PUSH_M,
    PUSH_GAP_M,
)


class Arms(ActionExecutor):
    """The goals of one episode's arms and grippers, as SimulatorBackend's actions and services report them:
    start and end between steps, commands() before a step and stepped() after it, call() for a plan.

    sim is the backend, which gives joints(side), the arm's measured joints, and reading(side), its gripper's
    reading. chains maps each side to its ArmChain."""

    def __init__(self, sim, chains):
        super().__init__(sim)
        self.chains = chains
        self.actions = sim.configuration.handlers("action")
        self.services = sim.configuration.handlers("service")
        self.start_q = {side: np.array(sim.joints(side), float) for side in SIDES}
        self.command = {side: q.copy() for side, q in self.start_q.items()}
        self.grip_goal = {side: float(np.clip(sim.reading(side), 0., 1.)) for side in SIDES}
        # per arm: whether it holds what a close caught, the lowest reading since its last motion began, the
        # width it holds when the close caught it and as the last check for a shift saw it, its joints after each
        # of the last 3 steps, and the plan of a move that runs with the other arm's
        self.grasped = dict.fromkeys(SIDES, False)
        self.grip_low = {side: float(sim.reading(side)) for side in SIDES}
        self.caught_width, self.held_width = dict.fromkeys(SIDES), dict.fromkeys(SIDES)
        self.trail = {side: [q.copy()] for side, q in self.start_q.items()}
        self.halted = False  # a move that runs together with the other arm's stopped early: the other stops too

    # -- readings --------------------------------------------------------------------------------------------
    def tcp(self, side):
        """The measured grasp point in the world, a 4x4 pose."""
        return self.chains[side].grasp_pose(self.sim.joints(side))

    def in_base(self, side, pose):
        """A world pose as [x, y, z, qx, qy, qz, qw] in the arm's base."""
        return [float(v) for v in H.seven(np.linalg.inv(self.chains[side].base) @ pose)]

    def squeezing(self, side):
        return self.grip_goal[side] <= .05

    def holding(self, side):
        """True: closed on something; False: open, or closed fully; None: the fingers did not close."""
        if not self.squeezing(side):
            return False
        reading = self.sim.reading(side)
        return None if reading >= JAMMED else reading > CLOSED

    def carrying(self, side):
        """It holds what a close caught, and has neither let go of it nor dropped it since."""
        return self.grasped[side] and self.holding(side) is True

    def other_offset(self, side):
        """How far the other arm's links are off its own command, and how close the arms' centre lines are (m)."""
        other = SIDES[1 - SIDES.index(side)]
        theirs = self.chains[other].link_points(self.sim.joints(other))
        gap = H.arm_gap(self.chains[side].link_points(self.sim.joints(side)), theirs)
        pushed = float(np.max(np.linalg.norm(theirs - self.chains[other].link_points(self.command[other]), axis=1)))
        return pushed, gap

    def pushes_other(self, side):
        pushed, gap = self.other_offset(side)
        return pushed > OTHER_PUSH_M and gap < PUSH_GAP_M

    def call(self, operation, request):
        side, handler = self.services[operation]
        return handler(self, side, request)

    # -- lifecycle -------------------------------------------------------------------------------------------
    def commands(self):
        """What every group is commanded for the next step: each arm's joint targets and each gripper's opening."""
        out = {}
        for side in SIDES:
            out[f"{side}_arm"], out[f"{side}_gripper"] = self.command[side], [self.grip_goal[side]]
        return out

    def prepare(self, operation, goal):
        if not isinstance(goal, dict):
            raise Refused("a goal is a JSON object")
        side, handler = self.actions[operation]
        routine = handler(self, side, goal)
        self.replace_group(operation.partition("/")[0])
        return routine

    def interrupt(self, operation, routine, reason):
        side, group = operation.partition("_")[0], operation.partition("/")[0]
        if group.endswith("_arm"):
            self.command[side] = np.array(self.sim.joints(side), float)  # hold where it is
        return self._finish(operation, {"stop_reason": "ended"}, reason)

    def advance(self, operation, routine):
        try:
            next(routine)
        except StopIteration as stop:
            return self._finish(operation, stop.value)
        side, group = operation.partition("_")[0], operation.partition("/")[0]
        feedback = ({"pose": self.in_base(side, self.tcp(side))} if group.endswith("_arm")
                    else {"reading": float(self.sim.reading(side))})
        return running({group: self.commands()[group]}, feedback)

    def _finish(self, operation, result, text=None):
        side, group = operation.partition("_")[0], operation.partition("/")[0]
        result = dict(result)
        reason = result["stop_reason"]
        done = reason == "reached" or (reason == "blocked" and result.get("contact"))
        if group.endswith("_arm") and reason != "unreachable":
            result["pose"] = self.in_base(side, self.tcp(side))
        result["message"] = text or self._words(operation, result)
        return finished(done, {group: self.commands()[group]}, result)

    @staticmethod
    def _words(operation, result):
        reason = result["stop_reason"].replace("_", " ")
        if reason == "unreachable":
            return f"unreachable: {result['reason']}"
        steps = f" after {result.get('steps', 0)} steps"
        if operation.endswith("/move"):
            return (f"{reason}: {result['position_error_m']:.3f} m and {result['orientation_error_rad']:.3f} rad from "
                    f"the pose, {result['lag_m']:.3f} m behind its command{steps}")
        if operation.endswith("/home"):
            return f"{reason}: {result['position_error_m']:.3f} m from the start pose{steps}"
        return f"{reason}: reading {result['reading']:.3f}, the pads {result['width_m']:.4f} m apart{steps}"

    def stepped(self):
        """After a step: note what every arm did, then advance every goal."""
        for side in SIDES:
            self.grip_low[side] = min(self.grip_low[side], float(self.sim.reading(side)))
            self.trail[side] = [*self.trail[side][-2:], np.array(self.sim.joints(side), float)]
        super().stepped()
        if not any(operation.endswith("/move") for operation in self.active):
            self.halted = False
