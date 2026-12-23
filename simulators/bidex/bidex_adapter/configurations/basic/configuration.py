"""Standard devices, command mapping and observations for bidex."""
import numpy as np

from kinex_sim.core import ActionLayout, CommandGroup
from kinex_sim.core.devices import device_inventory
from kinex_sim.core.mujoco_rendering import camera_pose, intrinsics, render_depth
from ...episodes import CAMERAS

# BiDexEnv's right-first packing: arm_joint_position (14), then dex_joint_position (44).
GROUPS = {"right_arm": "right_franka_jnt_ids", "left_arm": "left_franka_jnt_ids",
          "right_hand": "right_sharpa_jnt_ids", "left_hand": "left_sharpa_jnt_ids"}


class Devices:
    @property
    def devices(self):
        return device_inventory(self.layout, CAMERAS, depth=tuple(CAMERAS))

    def _index(self):
        model, groups, joints = self.env.model, [], []
        for name, attribute in GROUPS.items():
            ids = list(getattr(self.env, attribute))
            if len(ids) != (7 if name.endswith("arm") else 22):
                raise ValueError(f"{self.task} lacks the {name} joints")
            # No bounds: the evaluator passes targets to the actuators unchanged, and MuJoCo bounds them.
            groups.append(CommandGroup(name, tuple(range(len(joints), len(joints) + len(ids))),
                                       (-np.inf,) * len(ids), (np.inf,) * len(ids)))
            joints += ids
        self._qpos, self._qvel = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
        self.layout = ActionLayout(tuple(model.joint(j).name for j in joints), tuple(groups))

    def state(self):
        """Arm and hand joints in radians, right side first, as BiDexEnv packs them."""
        return self.env.data.qpos[self._qpos].copy(), self.env.data.qvel[self._qvel].copy()

    def _scene(self, camera):
        if camera not in self.cameras:
            raise KeyError(camera)
        env = self.env
        env.renderer.update_scene(env.data, camera=env.camera_ids[camera],
                                  scene_option=env._scene_option)
        return env.renderer

    def render(self, camera):
        """(H, W, 3) uint8 RGB, as BiDexEnv renders its observations."""
        return self._scene(camera).render().copy()

    def render_depth(self, camera):
        return render_depth(self._scene(camera), self.env.model)

    def intrinsics(self, camera):
        return intrinsics(self.env.model, self.env.camera_ids[camera], self.env.img_width, self.env.img_height)

    def camera_pose(self, camera):
        return camera_pose(self.env.data, self.env.camera_ids[camera])

    def apply_targets(self, action):
        action = np.asarray(action, dtype=float)
        # The evaluator's physics and subtask tracking, without rendering the policy's images.
        return self.env.step_physics_only(
            {"arm_joint_position": action[:14], "dex_joint_position": action[14:]})
