"""Short base-relative X5 moves with HexaShell's joint solver and gripper actions."""
from functools import partial

import numpy as np

from kinex_sim.core.actions import finished, running
from kinex_sim.manipulation import RelativeMove

from ...move import TCP
from ..hexashell import kinematics as H
from ..hexashell.arm import _dropped
from ..hexashell.configuration import controller
from ..hexashell.controller import Arms
from ..hexashell.descriptions import NUMBERS
from ..hexashell.gripper import GRIPPER
from ..model import Camera, Configuration, Device, Operation


def move(arms, side, goal):
    return RelativeMove(arms.in_base(side, arms.tcp(side)), goal, np.linalg.norm(TCP))


class VisualArms(Arms):
    """Recompute one joint command at a time from the measured joints of each arm."""

    def interrupt(self, operation, routine, reason):
        if not isinstance(routine, RelativeMove):
            return super().interrupt(operation, routine, reason)
        return self.hold(operation, routine, "ended", reason)

    def hold(self, operation, motion, reason, text=None):
        side, group = operation.partition("_")[0], operation.partition("/")[0]
        self.command[side] = np.array(self.sim.joints(side), float)
        return finished(motion.succeeded(reason), {group: self.command[side]}, motion.result(reason, text))

    def advance(self, operation, routine):
        if not isinstance(routine, RelativeMove):
            return super().advance(operation, routine)
        side, group = operation.partition("_")[0], operation.partition("/")[0]
        chain, q = self.chains[side], self.sim.joints(side)
        reason = routine.observe(self.in_base(side, chain.grasp_pose(q)))
        if _dropped(self, side):
            reason = "dropped"
        if reason:
            return self.hold(operation, routine, reason)

        # Stay on the local IK branch. Bound the largest joint increment even near a singularity.
        waypoint = chain.base @ H.matrix(routine.reference())
        solution = H.refine(chain, waypoint, q)
        delta = solution.q - q
        command = q + delta / max(1., np.max(np.abs(delta)) / H.GENTLE.joint)
        if not solution.clear or chain.clearance_problems(command):
            return self.hold(operation, routine, "blocked")
        self.command[side] = command
        return running({group: command}, routine.feedback())


ARM = ("ARX X5 %(side)s arm moving %(side)s_gripper/tcp by short relative moves in %(side)s_arm/base, whose +x "
       "points horizontally away from head_camera toward the far edge of the table, +y left in its image and +z up.")
POSE = ("Measured %(side)s_arm/flange pose in %(side)s_arm/base, stamped at acquisition: transforms[0].translation "
        "in metres, transforms[0].rotation a quaternion xyzw.")
MOVE = ("Move %(side)s_gripper/tcp relative to its measured start, in %(side)s_arm/base axes: delta_m [dx, dy, dz] "
        "translates it by at most 0.05 m; rotvec_rad [rx, ry, rz], the right-hand axis times the angle, turns it "
        "about its own position by at most 0.35 rad. Omit either vector for zero. Each %(period)s s step corrects "
        "measured errors. Feedback gives position_error_m, orientation_error_rad and steps. Result adds "
        "stop_reason. Succeeds within 2 mm and 0.035 rad (reached). Holds on stalled, diverging, blocked by table "
        "clearance, dropped, max_steps (12) or ended by a newer move or stop.")
GRIP = ("ARX X5 %(side)s parallel two-finger gripper, commanded by goals. A closed grip squeezes past the finger "
        "stop, and keeps squeezing. %(side)s_gripper/tcp is the pad centre; it approaches along its +x axis and "
        "the fingers close along its y axis. A goal's reading is the opening last applied, which stays within a "
        "fifth of the range of the fingers: fingers stopped on something read wider than closed.")


class VisualDevice(Device):
    def profile(self, rigs, side, part, base, values):
        profile = super().profile(rigs, side, part, base, values)
        if part == "arm":
            # No arm model: pose_state gives the flange, on which the gripper and wrist camera mount.
            del profile["model"], profile["home"], profile["limits"], profile["operations"]["joint_state"]
            profile["frames"]["flange"] = {"parent": f"{side}_arm:base"}
            profile["runtime"]["observation"] = "pose_state"
            profile["operations"]["pose_state"]["description"] = POSE % values
        return profile


class VisualCamera(Camera):
    def profile(self, rigs, name, view, intrinsics, base, clipping):
        profile = super().profile(rigs, name, view, intrinsics, base, clipping)
        del profile["operations"]["camera_info"]
        return profile


configuration = Configuration(
    VisualDevice(ARM, targets=False, publish_joint_state=False,
                 operations=(Operation("move", "action", "custom_interfaces/action/Json", MOVE, move),)),
    VisualDevice(GRIP, targets=False, operations=GRIPPER.operations),
    VisualCamera(depth=False, publish_geometry=False),
    controller=partial(controller, executor=VisualArms), parameters=NUMBERS)
