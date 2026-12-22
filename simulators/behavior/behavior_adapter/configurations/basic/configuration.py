"""Standard devices, command mapping and observations for behavior."""

import numpy as np

from kinex_sim.core.devices import device_inventory
from kinex_sim.core.gpu import values
from ...environment import rotation

OPTICAL = np.diag([1., -1., -1.])  # USD cameras look along -z with +y up; ROS optical is +z, +y down


def pose_matrix(position, quaternion_xyzw):
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rotation(quaternion_xyzw), values(position)
    return matrix


class Devices:
    @property
    def cameras(self):
        return tuple(self.r1pro.cameras)

    @property
    def devices(self):
        return device_inventory(self.layout, {name: name for name in self.cameras}, depth=self.cameras)

    def state(self):
        return self.r1pro.state(self.episode)

    def _sensor(self, camera):
        if camera not in self.cameras:
            raise KeyError(camera)
        return self.episode.robot.sensors[self.r1pro.cameras[camera]]

    def intrinsics(self, camera):
        """Isaac's symmetric pinhole with square pixels: the optical axis through the image
        center, in ROS pixel-center coordinates."""
        sensor = self._sensor(camera)
        width, height = sensor.image_width, sensor.image_height
        fx = float(sensor.focal_length) * width / float(sensor.horizontal_aperture)
        return width, height, fx, fx, (width - 1) / 2., (height - 1) / 2.

    def _camera_frame(self, camera):
        """A camera's USD frame (4x4) in the world."""
        return pose_matrix(*self._sensor(camera).get_position_orientation())

    def camera_pose(self, camera):
        """Optical-frame pose (4x4) in the world frame."""
        matrix = self._camera_frame(camera)
        matrix[:3, :3] = matrix[:3, :3] @ OPTICAL
        return matrix

    def _frame(self, camera):
        """RGB and z-depth of the camera's last frame, read once per step. OmniGibson delivers a render's frame at the
        next render, so frames show the previous step, as the evaluator's do."""
        if camera not in self._frames:
            sensor = self._sensor(camera)
            observation, _ = sensor.get_obs()
            rgb, depth = observation["rgb"], observation["depth_linear"]
            rgb = rgb.detach().cpu().numpy() if hasattr(rgb, "detach") else np.asarray(rgb)
            shape = (sensor.image_height, sensor.image_width)
            if rgb.dtype != np.uint8 or rgb.shape[:2] != shape or values(depth).shape != shape:
                raise RuntimeError(f"{camera} produced no valid RGB-D frame")
            self._frames[camera] = (np.ascontiguousarray(rgb[..., :3]), values(depth).astype(np.float32))
        return self._frames[camera]

    def render(self, camera):
        return self._frame(camera)[0]

    def render_depth(self, camera):
        """Metres along the optical axis (OmniGibson's depth_linear)."""
        return self._frame(camera)[1]

    def link_pose(self, link):
        """A robot link's world pose (4x4), for geometry checks."""
        return pose_matrix(*self.episode.robot.links[link].get_position_orientation())

    def apply_targets(self, action):
        return self.episode.step(np.asarray(action, dtype=np.float32))  # the evaluator's action vector
