"""Official LIBERO physics with native Panda joint or OSC_POSE control."""
import os
import random

os.environ.setdefault('MUJOCO_GL', 'egl')

import mujoco as mj  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from kinex_sim.core import ActionLayout, CommandGroup
from kinex_sim.core.actions import ActionBackend
from kinex_sim.core.devices import device_inventory, spectator_views
from kinex_sim import manipulation
from .assets import check_task, configure, task_files, task_spec
from .configurations import CONFIGURATIONS, visual

OPTICAL = np.diag([1., -1., -1.])
INITIALIZATION_STEPS = 5
CAMERAS = {'agentview': 'camera_agentview', 'robot0_eye_in_hand': 'camera_wrist'}
GRIP_TOLERANCE = .001  # metres of finger_joint1 within which the gripper holds


class LiberoSim(ActionBackend):
    default_task = 'libero-spatial-01'
    period = 1 / 20
    finger_open = .04

    def __init__(self, *, cameras=tuple(CAMERAS), width=256, height=256,
                 max_steps=None, early_stop=False, configuration=None):
        if configuration not in CONFIGURATIONS:
            raise ValueError(f'LIBERO has no configuration {configuration!r}')
        self.configuration = configuration
        self.control = CONFIGURATIONS[configuration]
        self.actions = visual.ACTIONS if self.control is visual else ()
        self.publish_camera_geometry = self.control is not visual
        self.cameras, self.width, self.height = tuple(cameras), width, height
        self.max_steps = max_steps
        self.early_stop = early_stop
        self.wrapper = self._spectator = None
        self.spectators = ()

    @property
    def env(self):
        return self.wrapper.env

    @property
    def robot(self):
        return self.env.robots[0]

    @property
    def model(self):
        return self.env.sim.model._model

    @property
    def data(self):
        return self.env.sim.data._data

    @property
    def devices(self):
        return device_inventory(self.layout, {CAMERAS[camera]: camera for camera in self.cameras})

    def configure_spectators(self, width=960, height=720, views=None):
        self.spectators = spectator_views((('third_person', 'agentview'), ('wrist', 'robot0_eye_in_hand')),
                                          width, height, views)

    def reset(self, task, seed, randomize=True):
        """Load upstream's initial state seed modulo their number, the one its evaluation gives episode seed
        (libero/lifelong/metric.py); randomize has no effect."""
        runtime = configure()
        spec = task_spec(task)
        task = spec['native_task']
        check_task(runtime, task)
        candidate = LiberoSim(cameras=self.cameras, width=self.width, height=self.height,
                              max_steps=self.max_steps, early_stop=self.early_stop,
                              configuration=self.configuration)
        candidate.spectators = self.spectators
        # Native construction uses process RNGs. A failed reset must also preserve
        # the live episode's future randomness.
        python_rng, numpy_rng = random.getstate(), np.random.get_state()
        try:
            candidate._initialize(runtime, spec, seed, randomize)
            if hasattr(self, 'layout') and candidate.layout != self.layout:
                raise ValueError('reset cannot change the action layout')
        except BaseException:
            candidate.close()
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)
            raise
        self.close()
        self.__dict__.update(candidate.__dict__)
        self.executor = visual.VisualActions(self) if self.control is visual else None

    def _initialize(self, runtime, spec, seed, randomize):
        import torch
        from libero.libero.benchmark import task_maps
        from libero.libero.envs.env_wrapper import ControlEnv

        self.task, self.seed = spec['native_task'], seed
        # The suite task's language, which upstream's evaluation embeds for its policy (libero/lifelong/evaluate.py).
        self.description = {'instruction': task_maps[spec['suite']][spec['task_name']].language}
        bddl, state_file = task_files(runtime, self.task)
        # Only trusted files from the pinned upstream are deserialized.
        states = torch.load(state_file, map_location='cpu', weights_only=False)
        index = seed % len(states)
        random.seed(seed)
        np.random.seed(seed)
        self.wrapper = ControlEnv.__new__(ControlEnv)
        self.wrapper.__init__(
            bddl_file_name=str(bddl), controller=self.control.CONTROLLER, use_camera_obs=False,
            has_renderer=False, has_offscreen_renderer=bool(self.cameras or self.spectators),
            camera_names=list(self.cameras),
            camera_widths=self.width, camera_heights=self.height, camera_depths=False,
            ignore_done=True, control_freq=20)
        self.wrapper.seed(seed)
        # The wrapper retries randomization forever. Let reset failures propagate.
        self.env.reset()
        self.wrapper.set_init_state(states[index])
        self.initialization = {'init_state_index': int(index), 'initialization_frames': INITIALIZATION_STEPS}
        for camera in (*self.cameras, *(v.source for v in self.spectators)):
            if mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_CAMERA, camera) < 0:
                raise ValueError(f'unknown camera: {camera}')
        self._index()
        self.control.initialize(self, INITIALIZATION_STEPS)
        self._time_origin = float(self.data.time)
        self.steps, self.done = 0, False
        self.success = bool(self.wrapper.check_success())
        self.reward = float(self.env.reward())
        if self.spectators:
            from kinex_sim.core.mujoco_rendering import SpectatorRenderer
            context = self.env.sim._render_context_offscreen
            self._spectator = SpectatorRenderer(self.model, self.data, self.spectators,
                                               restore_context=context.gl_ctx, options=context.vopt)
            self._spectator.capture()

    def _index(self):
        robot, model = self.robot, self.model
        self._qpos = list(robot._ref_joint_pos_indexes)
        self._qvel = list(robot._ref_joint_vel_indexes)
        bounds = model.jnt_range[robot._ref_joint_indexes]
        # The visual controller exposes the grip center and osc exposes the flange.
        tip = self.control.TIP
        self.layout = ActionLayout(tuple(robot.robot_joints) + ('finger_joint1',), (
            CommandGroup('arm', tuple(range(7)), tuple(bounds[:, 0]), tuple(bounds[:, 1]), tip=tip,
                         targets=not self.actions, publish_joint_state=self.control is not visual),
            CommandGroup('gripper', (7,), (0.,), (self.finger_open,), scalar=True, targets=not self.actions)))
        # The arm base, and the grip site OSC tracks in the flange's frame; both are fixed.
        self._base = self._frame('body', robot.robot_model.root_body)
        self._grip = np.linalg.inv(self._frame('body', robot.robot_model.eef_name)) @ self._frame(
            'site', robot.controller.eef_name)

    def _frame(self, kind, name):
        """A body's or site's world pose as a float64 4x4 transform."""
        element = getattr(self.data, kind)(name)
        result = np.eye(4)
        result[:3, :3], result[:3, 3] = element.xmat.reshape(3, 3), element.xpos
        return result

    @property
    def time_s(self):
        return float(self.data.time) - self._time_origin

    def state(self):
        # finger_joint1 is half the summed travel of both fingers.
        fingers = self.robot._ref_gripper_joint_pos_indexes
        velocities = self.robot._ref_gripper_joint_vel_indexes
        return (np.r_[self.data.qpos[self._qpos], self.data.qpos[fingers] @ [.5, -.5]],
                np.r_[self.data.qvel[self._qvel], self.data.qvel[velocities] @ [.5, -.5]])

    def _advance(self, action, pose=None):
        # LIBERO integrates a gripper direction (-1 opens, +1 closes); steer it to the target.
        error = action[-1] - self.state()[0][-1]
        direction = 0. if abs(error) < GRIP_TOLERANCE else -1. if error > 0 else 1.
        result = self.control.advance(self, action, pose, direction)
        self.env.sim.forward()
        return result

    def tip_pose(self, group):
        """Measured control point in arm/base. Its axes follow the flange in both modes."""
        return self.tcp_pose(group) if self.control is visual else self._flange_pose()

    def _flange_pose(self):
        pose = np.linalg.inv(self._base) @ self._frame('body', self.robot.robot_model.eef_name)
        return np.r_[pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_quat()]

    def tcp_pose(self, group):
        return manipulation.tcp(self._flange_pose(), self._grip[:3, 3])

    def move_command(self, group, motion):
        return motion.reference().tolist()

    def opening(self, group):
        return float(np.clip(self.state()[0][-1] / self.finger_open, 0., 1.))

    def step(self, action, poses=None):
        if self.done:
            raise RuntimeError('episode is done')
        if self.executor is not None:
            action, poses = np.array(action, dtype=float), dict(poses or {})
            self.executor.apply(action, poses)
        _, reward, done, _ = self._advance(action, (poses or {}).get('arm'))
        self.steps += 1
        self.reward = float(reward)
        # Upstream's success is env.step's done: the BDDL goal on the kinematics the step leaves, before the
        # forward above refreshes them.
        self.success = bool(done)
        self.done = bool((self.max_steps and self.steps >= self.max_steps) or (self.early_stop and self.success))
        if self.executor is not None:
            self.executor.stepped()

    @staticmethod
    def _quat(matrix):
        quat = np.empty(4)
        mj.mju_mat2Quat(quat, np.asarray(matrix).reshape(9))
        return quat

    def camera_pose(self, camera):
        cid = self.model.camera(camera).id
        return (self.data.cam_xpos[cid].copy(),
                self._quat(self.data.cam_xmat[cid].reshape(3, 3) @ OPTICAL))

    def intrinsics(self, camera):
        focal = .5 * self.height / np.tan(np.deg2rad(self.model.camera(camera).fovy[0]) / 2)
        w, h = self.width, self.height
        return w, h, float(focal), float(focal), (w - 1) / 2., (h - 1) / 2.

    def render(self, camera):
        if camera not in self.cameras:
            raise KeyError(camera)
        # robosuite 1.4 does not select its GL context inside MjSim.render.
        # Reset candidates and independent spectator capture can change it.
        self.env.sim._render_context_offscreen.gl_ctx.make_current()
        return np.ascontiguousarray(self.env.sim.render(camera_name=camera,
                                   width=self.width, height=self.height)[::-1])

    def render_spectators(self):
        return self._spectator.capture()

    def spectator_intrinsics(self, name):
        return self._spectator.intrinsics(name)

    def close(self):
        if self._spectator is not None:
            self._spectator.close()
            self._spectator = None
        if self.wrapper is not None:
            if hasattr(self.wrapper, 'env'):
                context = getattr(self.env.sim, '_render_context_offscreen', None)
                if context is not None:
                    context.gl_ctx.make_current()
                self.wrapper.close()
            self.wrapper = None
