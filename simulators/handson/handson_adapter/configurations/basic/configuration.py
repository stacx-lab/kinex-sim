"""Standard devices, command mapping and observations for handson."""

import numpy as np

from kinex_sim.core import ActionLayout, CommandGroup
from kinex_sim.core.devices import device_inventory
from .cameras import CAMERAS, OPENGL_TO_OPTICAL, lens

SIDES = ("right", "left")


def values(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=float)


def world_pose(position, quaternion):
    """A 4x4 world pose from an Isaac Lab position and quaternion."""
    from handson.evaluation.cameras import pose_matrix
    from handson.sim.isaaclab.compat import quat_isaaclab_to_wxyz
    return pose_matrix(values(position), quat_isaaclab_to_wxyz(values(quaternion)))


def matrix(pose):
    """The 4x4 transform of a pose [x, y, z, qx, qy, qz, qw]."""
    from scipy.spatial.transform import Rotation
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = Rotation.from_quat(pose[3:]).as_matrix(), pose[:3]
    return result


def pose(transform):
    """[x, y, z, qx, qy, qz, qw] of a 4x4 transform."""
    from scipy.spatial.transform import Rotation
    return np.r_[transform[:3, 3], Rotation.from_matrix(transform[:3, :3]).as_quat()]


class Devices:
    @property
    def devices(self):
        return device_inventory(self.layout, {name: name for name in CAMERAS})

    def _index(self):
        names, groups, self._ids, self._slices = [], [], {}, {}
        for side in SIDES:
            robot = self.env._robots[side]
            joints, limits = list(robot.joint_names), values(robot.data.joint_pos_limits[0])
            self._ids[side], self._slices[side] = [], []
            for part, ids in (("arm", self.env._arm_joint_ids[side]), ("hand", self.env._hand_joint_ids[side])):
                ids, offset = [int(i) for i in ids], len(names)
                names += [joints[i] for i in ids]
                self._ids[side] += ids
                self._slices[side].append(slice(offset, len(names)))
                # A hand's stop keeps its applied finger targets: at a contact its measured posture would loosen
                # the grasp, and Kinex stops every device a failed invocation commanded.
                groups.append(CommandGroup(f"{side}_{part}", tuple(range(offset, len(names))),
                                           tuple(limits[ids, 0]), tuple(limits[ids, 1]),
                                           tip="palm" if part == "arm" else None, keep_target=part == "hand"))
        self.layout = ActionLayout(tuple(names), tuple(groups))

    def state(self):
        """Measured arm and hand joints in radians, right side first."""
        robots = [self.env._robots[side] for side in SIDES]
        return tuple(np.concatenate([values(getattr(robot.data, field)[0])[self._ids[side]]
                                     for side, robot in zip(SIDES, robots)])
                     for field in ("joint_pos", "joint_vel"))

    def tip_pose(self, group):
        """An arm's measured palm pose [x, y, z, qx, qy, qz, qw] in its base."""
        from handson.eef52 import measured_palm_pose
        from handson.evaluation.cameras import pose_matrix
        side = group.removesuffix("_arm")
        palm, _ = measured_palm_pose(self.env, side)
        return pose(np.linalg.inv(self._base[side]) @ pose_matrix(palm[:3], palm[3:]))

    def held_arms(self):
        """The arms whose targets upstream's control path never asks for in this task, for checks: it applies the
        current targets once, without a physics step."""
        raw, asked = getattr(self.env, "_raw", self.env), set()  # t22's evaluator steps a view of its environment
        compute = raw._compute_arm_joint_target

        def probe(side, *args):
            asked.add(side)
            return compute(side, *args)
        raw._compute_arm_joint_target = probe
        try:
            raw._apply_joint_targets()
        finally:
            del raw._compute_arm_joint_target
        return [side for side in SIDES if side not in asked]

    def _body(self, side, link):
        robot = self.env._robots[side]
        state = robot.data.body_state_w[0, list(robot.body_names).index(link)]
        return world_pose(state[:3], state[3:7])

    def link_pose(self, side, link):
        """A robot body's world pose (rotation, translation), for geometry checks."""
        transform = self._body(side, link)
        return transform[:3, :3], transform[:3, 3]

    def fingertips(self, side):
        """Upstream's fingertip centres in the world, {<side>_finger<n>_tip: [x, y, z]}, as its task checks place
        them (_wuji_fingertip_positions), for geometry checks."""
        raw = getattr(self.env, "_raw", self.env)
        return {name: [float(v) for v in position] for name, position in raw._wuji_fingertip_positions(side).items()}

    def _camera(self, camera):
        from handson.evaluation.cameras import SENSORS
        return self.env._cameras[SENSORS[CAMERAS[camera]]]

    def intrinsics(self, camera):
        return lens(self._contract["cameras"][CAMERAS[camera]])

    def camera_pose(self, camera):
        """The rendered optical-frame pose (position, quaternion wxyz) in the world."""
        from scipy.spatial.transform import Rotation
        positions, quaternions = self._camera(camera)._view.get_world_poses()  # OpenGL camera axes
        matrix = world_pose(positions[0], quaternions[0]) @ OPENGL_TO_OPTICAL
        return matrix[:3, 3], Rotation.from_matrix(matrix[:3, :3]).as_quat()[[3, 0, 1, 2]]

    def render(self, camera):
        if camera not in CAMERAS:
            raise KeyError(camera)
        if self._frames is None or self._frames[0] != self.steps:
            # One native capture renders all three views; it never steps physics.
            from handson.evaluation.cameras import render_probe
            from handson.evaluation.native import capture
            # It places each camera at its drawn mount, as at the episode's camera seed.
            self._frames = self.steps, render_probe(self.env, {"task": self.task}, self._out, 0, self._camera_seed,
                                                    "kinex-sim", capture, save_png=False)
        return np.ascontiguousarray(self._frames[1][CAMERAS[camera]])

    def apply_targets(self, action, poses):
        action, command = np.asarray(action, dtype=float), {}
        for side in SIDES:
            target = poses[f"{side}_arm"]
            palm = np.zeros(7)  # upstream's "not commanded"
            if target is not None:
                world = pose(self._base[side] @ matrix(target))
                # Upstream's commands are xyz and quaternion wxyz with w >= 0, as EEF52 decodes a rotation vector.
                palm = np.r_[world[:3], np.copysign(1., world[6]) * world[[6, 3, 4, 5]]]
            command[side] = np.r_[palm, action[self._slices[side][1]]]
        return command
