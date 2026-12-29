"""Standard devices, command mapping and observations for robotwin."""
from pathlib import Path

import numpy as np

from kinex_sim.core import ActionLayout, CommandGroup
from kinex_sim.core.devices import device_inventory

SUBSTEPS = 10
CAMERAS = ("head_camera", "left_camera", "right_camera")
SIDES = ("left", "right")
# SAPIEN cameras look along +x with +y left and +z up; ROS optical frames look along +z.
OPTICAL = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])


def pose_matrix(pose):
    """SAPIEN Pose (p, q wxyz) -> 4x4."""
    w, x, y, z = pose.q
    matrix = np.eye(4)
    matrix[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    matrix[:3, 3] = pose.p
    return matrix


def wxyz(rotation):
    """Unit quaternion (w, x, y, z) with w >= 0 of a rotation matrix."""
    m = np.asarray(rotation, dtype=float)
    trace = np.trace(m)
    if trace > 0:
        s = 2 * np.sqrt(trace + 1)
        q = np.array([s / 4, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + m[i, i] - m[j, j] - m[k, k])
        q = np.zeros(4)
        q[0], q[1 + i] = (m[k, j] - m[j, k]) / s, s / 4
        q[1 + j], q[1 + k] = (m[j, i] + m[i, j]) / s, (m[k, i] + m[i, k]) / s
    return q if q[0] >= 0 else -q


class Devices:
    @property
    def devices(self):
        cameras = {camera: camera for camera in self.cameras}
        return device_inventory(self.layout, cameras, depth=tuple(cameras))

    def _index(self):
        robot = self.env.robot
        names, groups, self._arms, self._grippers = [], [], {}, {}
        for side in SIDES:
            entity = getattr(robot, f"{side}_entity")
            active = entity.get_active_joints()
            arm = getattr(robot, f"{side}_arm_joints")
            finger = getattr(robot, f"{side}_gripper")[0][0]
            lower, upper = getattr(robot, f"{side}_gripper_scale")
            self._arms[side] = (entity, [active.index(joint) for joint in arm])
            self._grippers[side] = (entity, active.index(finger), float(lower), float(upper))
            limits = np.array([joint.get_limits()[0] for joint in arm], dtype=float)
            offset = len(names)
            names += [joint.get_name() for joint in arm] + [f"{side}_gripper"]
            groups.append(CommandGroup(f"{side}_arm", tuple(range(offset, offset + len(arm))),
                                       tuple(limits[:, 0]), tuple(limits[:, 1])))
            groups.append(CommandGroup(f"{side}_gripper", (offset + len(arm),), (0.,), (1.,),
                                       scalar=True))
        self.layout = ActionLayout(tuple(names), tuple(groups))

    def state(self):
        """Arm joints in radians; grippers as the native normalized opening.

        The opening is the finger joint mapped through gripper_scale, so a
        measurement is also a valid native gripper command.
        """
        positions, velocities = [], []
        for side in SIDES:
            entity, indexes = self._arms[side]
            qpos, qvel = entity.get_qpos(), entity.get_qvel()
            _, finger, lower, upper = self._grippers[side]
            positions += [*qpos[indexes], (qpos[finger] - lower) / (upper - lower)]
            velocities += [*qvel[indexes], qvel[finger] / (upper - lower)]
        return np.asarray(positions, dtype=float), np.asarray(velocities, dtype=float)

    def _camera(self, name):
        cameras = self.env.cameras
        if name == "head_camera":
            return cameras.static_camera_list[cameras.static_camera_name.index(name)]
        if name in ("left_camera", "right_camera"):
            return getattr(cameras, name)
        raise KeyError(name)

    def camera_pose(self, camera):
        """Optical-frame pose (pos, quat_wxyz) in the world frame."""
        self.env._update_render()
        matrix = pose_matrix(self._camera(camera).get_global_pose())
        return matrix[:3, 3].copy(), wxyz(matrix[:3, :3] @ OPTICAL)

    def intrinsics(self, camera):
        """width, height, fx, fy, cx, cy with ROS pixel-center coordinates (SAPIEN uses pixel
        corners)."""
        k = self._camera(camera).get_intrinsic_matrix()
        return (self.width, self.height, float(k[0, 0]), float(k[1, 1]), float(k[0, 2]) - .5,
                float(k[1, 2]) - .5)

    def render(self, camera):
        if camera not in self.cameras:
            raise KeyError(camera)
        self.env._update_render()
        native = self._camera(camera)
        native.take_picture()
        color = np.asarray(native.get_picture("Color"))
        return np.ascontiguousarray((np.clip(color[..., :3], 0, 1) * 255).astype(np.uint8))

    def render_depth(self, camera):
        """Optical-axis depth at pixel centers from a raster twin of the camera.

        The ray-traced Position buffer holds the last sample, not the pixel center;
        a separate raster camera with the same projection leaves native RGB intact.
        """
        import sapien
        if camera not in self.cameras:
            raise KeyError(camera)
        native = self._camera(camera)
        if camera not in self._depth:
            depth = sapien.render.RenderCameraComponent(
                native.get_width(), native.get_height(),
                shader_dir=str(Path(sapien.__file__).parent / "vulkan_shader/default"))
            entity = sapien.Entity()
            entity.name = f"kinex_sim_depth_{camera}"
            entity.add_component(depth)
            self.env.scene.add_entity(entity)
            self._depth[camera] = depth
        depth = self._depth[camera]
        k = native.get_intrinsic_matrix()
        depth.set_perspective_parameters(native.get_near(), native.get_far(), float(k[0, 0]),
                                         float(k[1, 1]), float(k[0, 2]), float(k[1, 2]),
                                         float(k[0, 1]))
        self.env._update_render()
        depth.entity.set_pose(native.get_global_pose())
        self.env.scene.update_render()
        depth.take_picture()
        position = np.asarray(depth.get_picture("Position"))
        z = -position[..., 2].copy()
        z[(position[..., 3] >= 1) | ~np.isfinite(z) | (z <= 0)] = 0
        return z.astype(np.float32)

    def apply_targets(self, action, start):
        """Drive a moving arm along its frame with the trajectory's mean velocity."""
        robot = self.env.robot
        paths = {}
        for side, offset in zip(SIDES, (0, 7)):
            arm = slice(offset, offset + 6)
            target = action[arm]
            if start is None or np.array_equal(start[arm], target):
                robot.set_arm_joints(target, np.zeros(6), side)
            else:
                delta = target - start[arm]
                paths[side] = (start[arm], delta, delta / self.period)
        for substep in range(1, SUBSTEPS + 1):
            for side, (origin, delta, velocity) in paths.items():
                robot.set_arm_joints(origin + delta * (substep / SUBSTEPS), velocity, side)
            for side, index in zip(SIDES, (6, 13)):
                # Native saturation and per-call rate limit of the normalized setter.
                robot.set_gripper(action[index], side)
            self.env.scene.step()
            self.native_success = bool(self.env.check_success()) or self.native_success
