"""Standard devices, command mapping and observations for abc."""
import math
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from kinex_sim.core import ActionLayout, CommandGroup
from kinex_sim.core.devices import device_inventory

SIDES = ("left", "right")
GRIPPER_SCALE = 0.0475  # upstream _GRIPPER_CTRL_MAX: finger joint meters per policy unit
# MuJoCo cameras look along -z with y up; ROS optical frames look along +z with y down.
OPTICAL = np.diag([1.0, -1.0, -1.0])


def joint_names():
    names = []
    for side in SIDES:
        names += [f"{side}_joint{i}" for i in range(1, 7)] + [f"{side}_gripper"]
    return names


class Devices:
    @property
    def devices(self):
        cameras = {f"camera_{camera}": camera for camera in self.cameras}
        return device_inventory(self.layout, cameras, depth=tuple(cameras))

    def _index(self, model):
        def joint(name):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise ValueError(f"model has no joint {name}")
            return jid

        dofs, limits = [], {}
        for side in SIDES:
            arm = [joint(f"{side}_joint{i}") for i in range(1, 7)]
            dofs += [model.jnt_dofadr[j] for j in arm]
            dofs.append(model.jnt_dofadr[joint(f"{side}_left_finger")])
            lo = [model.jnt_range[j][0] if model.jnt_limited[j] else -math.inf for j in arm]
            hi = [model.jnt_range[j][1] if model.jnt_limited[j] else math.inf for j in arm]
            limits[side] = (np.array(lo), np.array(hi))
        self._dofs, self.limits = np.array(dofs), limits
        groups = []
        for side, offset in (("left", 0), ("right", 7)):
            lo, hi = limits[side]
            groups.append(CommandGroup(f"{side}_arm", tuple(range(offset, offset + 6)),
                                       tuple(lo), tuple(hi)))
            groups.append(CommandGroup(f"{side}_gripper", (offset + 6,), (0.0,), (1.0,),
                                       scalar=True))
        self.layout = ActionLayout(tuple(joint_names()), tuple(groups))
        self._camera_ids = {
            c: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, c) for c in self.cameras
        }

    def state(self):
        """14-D positions (policy space) and velocities in the same units."""
        pos = np.asarray(self.env.get_state(), dtype=float)
        vel = np.asarray(self.env.data.qvel[self._dofs], dtype=float)
        vel[[6, 13]] /= GRIPPER_SCALE
        return pos, vel

    def camera_pose(self, camera):
        """Optical-frame pose (pos, quat_wxyz) in the world frame."""
        cid = mujoco.mj_name2id(self.env.model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        if cid < 0:
            raise KeyError(camera)
        d = self.env.data
        rot = d.cam_xmat[cid].reshape(3, 3) @ OPTICAL
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, rot.flatten())
        return d.cam_xpos[cid].copy(), quat

    def intrinsics(self, camera):
        """width, height, fx, fy, cx, cy in pixels."""
        m, cid = self.env.model, self._camera_ids[camera]
        if m.cam_sensorsize[cid].any():
            raise NotImplementedError("cameras with sensorsize are not supported")
        w, h = self.width, self.height
        fy = (h / 2) / math.tan(math.radians(m.cam_fovy[cid]) / 2)
        return w, h, fy, fy, (w - 1) / 2, (h - 1) / 2

    def _scene(self, camera):
        if camera not in self.cameras:
            raise KeyError(camera)
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.env.model, height=self.height, width=self.width)
        self._renderer.update_scene(self.env.data, camera=camera)
        return self._renderer

    def render(self, camera):
        """(H, W, 3) uint8 RGB."""
        return self._scene(camera).render().copy()

    def render_depth(self, camera):
        """(H, W) float32 metres along the optical axis; 0 where nothing is within the clip range."""
        from kinex_sim.core.mujoco_rendering import render_depth
        return render_depth(self._scene(camera), self.env.model)

    def apply_targets(self, action):
        return self.env.step(
            np.asarray(action, dtype=np.float32), render_obs=False
        )
