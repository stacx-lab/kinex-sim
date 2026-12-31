"""One upstream DROID evaluation episode in an Isaac Sim 5.1 worker."""
from functools import cache
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

from kinex_sim.catalog import resolve
from kinex_sim.core.backend import Backend
from kinex_sim.core.devices import device_inventory
from kinex_sim.core.gpu import single_gpu, values

from .assets import local_material_layers, task_file
from .configurations.abs_ik import configuration as abs_ik
from .configurations.basic import configuration as basic
from .configurations.basic.configuration import CAMERAS, JOINTS

VIEWPORT = "egocentric_mirrored_camera"


@cache
def launch_app():
    """Kit can start only once per interpreter. Only the worker's main thread calls it."""
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    renderer = single_gpu()
    import cv2  # noqa: F401  RoboLab imports OpenCV before Isaac Lab
    import torch  # noqa: F401
    from isaaclab.app import AppLauncher

    class SingleGPU(AppLauncher):
        def _config_resolution(self, launcher_args):
            super()._config_resolution(launcher_args)
            # Vulkan's index can differ from the CUDA ordinal on shared machines.
            self._sim_app_config.update(active_gpu=renderer, physics_gpu=0, multi_gpu=False,
                                        max_gpu_count=1)

    argv, sys.argv = sys.argv, sys.argv[:1]
    try:
        return SingleGPU(device="cuda:0", headless=True, enable_cameras=True).app
    finally:
        sys.argv = argv


class RoboLabSim(Backend):
    default_task = "BananaInBowlTask"
    period = 1 / 15
    camera_rate_hz = 15.
    cameras = tuple(CAMERAS.values())
    SPECTATORS = (("viewport", VIEWPORT), ("left", CAMERAS["left_camera"]),
                  ("right", CAMERAS["right_camera"]), ("wrist", CAMERAS["wrist_camera"]))

    def __init__(self, *, max_steps=None, early_stop=False, configuration=None):
        if configuration not in (None, "basic", "abs_ik"):
            raise ValueError(f"Unknown RoboLab configuration {configuration!r}")
        self.control = abs_ik if configuration == "abs_ik" else basic
        self.max_steps, self.early_stop = max_steps, early_stop
        self.env = self._temporary = None
        self.steps = 0
        self.success = self.done = False
        self.reward = 0.
        self._result = None

    def load(self, task, seed, *, run_index_offset=0, instruction_type=None,
             init_pose_noise=None, init_pose_objects=None, init_pose_workspace=None):
        self.task = resolve("robolab", task=task)[2]["native_task"]
        if seed < 0 or run_index_offset < 0:
            raise ValueError("seed and run_index_offset must be nonnegative")
        self.seed = seed
        launch_app()
        local_material_layers()
        from robolab.constants import PACKAGE_DIR, set_output_dir
        from robolab.core.environments import create_env, get_envs
        from robolab.core.task.instruction import primary_instruction
        from robolab.eval.runner import init_pose_event_from_args
        from robolab.registrations.droid.camera_presets import WRIST_LEFT_RIGHT

        run = os.environ.get("KINEX_SIM_RUN_DIR")
        if not run:
            self._temporary = tempfile.TemporaryDirectory(prefix="kinex-sim-robolab-")
            run = self._temporary.name
        set_output_dir(str(Path(run) / "robolab"))
        events = init_pose_event_from_args(SimpleNamespace(
            init_pose_noise=init_pose_noise, init_pose_objects=init_pose_objects,
            init_pose_workspace=init_pose_workspace))
        self.control.register(task_file(Path(PACKAGE_DIR), self.task), WRIST_LEFT_RIGHT)
        scene, = get_envs(task=self.task)
        self.env, cfg = create_env(scene, device="cuda:0", seed=seed, num_envs=1,
                                   instruction_type=instruction_type, events=events)
        env = self.env
        self.period = float(env.step_dt)
        self.initialization = {"native_seed": seed, "run_index": run_index_offset, "scene": scene}
        primary, text = primary_instruction(cfg.instruction)
        self.description = {"instruction": text, **{k: v for k, v in cfg.instruction.items() if k != primary}}
        # A realtime run has no horizon. Keep time_out from freezing it at the evaluation budget.
        if self.max_steps is None:
            cfg.episode_length_s = 2**31 * self.period

        # robolab.eval.runner and run_episode set the run index, reset twice, then arm the recorder.
        env.run_index = run_index_offset
        env.reset()
        self.obs, _ = env.reset()
        env.recorder_manager.set_hdf5_file(f"run_{run_index_offset}.hdf5")
        env.recorder_manager.set_episode_index(0, env_ids=[0])
        self.robot = env.scene["robot"]
        self._indices = [self.robot.joint_names.index(j) for j in (*JOINTS, "finger_joint")]
        limits = values(self.robot.data.joint_pos_limits[0, self._indices[:7]])
        self.layout = self.control.layout(limits)
        self.devices = device_inventory(self.layout, CAMERAS)

    def state(self):
        p = self.obs["proprio_obs"]
        position = np.r_[values(p["arm_joint_pos"][0]), values(p["gripper_pos"][0])]
        velocity = values(self.robot.data.joint_vel[0, self._indices])
        velocity[-1] /= np.pi / 4
        return position, velocity

    def tip_pose(self, group):
        p = self.obs["proprio_obs"]
        # ee_* is the flange in the robot root. eef_* would be the rotated control frame.
        w, x, y, z = values(p["ee_quat"][0])
        return np.r_[values(p["ee_pos"][0]), x, y, z, w]

    def step(self, action, poses=None):
        import torch
        from robolab.core.logging.results import get_current_subtask_info

        # After an early verdict, a world without --early-stop still accepts commands.
        # Release RoboLab's action mask without resetting physics or changing the first verdict.
        if self._result is not None and self.env.all_terminated:
            self.env.reset_eval_state()
        target = self.control.command(self, action, poses)
        batch = torch.as_tensor(target, dtype=torch.float32, device=self.env.device).unsqueeze(0)
        self.obs, _, terminated, _, _ = self.env.step(batch)
        self.steps += 1
        self.done = self.max_steps is not None and self.steps >= self.max_steps
        if self._result is None:
            info = get_current_subtask_info(self.env) or {}
            self._score(self.env.get_env_results()[0], info, bool(terminated[0]))

    def _score(self, result, info, terminated):
        # Ignore raw termination flags rejected by RobolabEnv's first-two-steps artifact gate.
        self.success = result["success"] is True
        self.reward = 1. if self.success else float(info.get("score") or 0.)
        if result["success"] is not None:
            self._result = result
            if self.early_stop and (self.success or terminated):
                self.done = True
                self.stop = ("success", None) if self.success else ("failure", info.get("info") or None)

    def measures(self):
        return {"robolab_step": self._result["step"] if self._result else None}

    def intrinsics(self, camera):
        sensor = self.env.scene[camera]
        height, width = sensor.image_shape
        k = values(sensor.data.intrinsic_matrices[0])
        return width, height, k[0, 0], k[1, 1], k[0, 2] - .5, k[1, 2] - .5

    def camera_pose(self, camera):
        """Optical frame in the world for checking the exported camera mounts."""
        sensor = self.env.scene[camera]
        # By default Isaac Lab only caches the pose at initialization, even on the wrist.
        sensor._update_poses([0])
        return values(sensor.data.pos_w[0]), values(sensor.data.quat_w_ros[0])

    def render(self, camera):
        group = "viewport_cam" if camera == VIEWPORT else "image_obs"
        return self.obs[group][camera][0].cpu().numpy().copy()

    def spectator_intrinsics(self, name):
        view = next(v for v in self.spectators if v.name == name)
        width, height, fx, fy, _, _ = self.intrinsics(view.source)
        return fx * view.width / width, fy * view.height / height, (view.width - 1) / 2, (view.height - 1) / 2

    def render_spectators(self):
        import cv2
        return {v.name: cv2.resize(self.render(v.source), (v.width, v.height),
                                   interpolation=cv2.INTER_AREA) for v in self.spectators}

    def close(self):
        try:
            if self.env is not None:
                from robolab.core.environments import end_episode
                env, self.env = self.env, None
                try:
                    end_episode(env)
                finally:
                    env.close()
        finally:
            if self._temporary:
                self._temporary.cleanup()
