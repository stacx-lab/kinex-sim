"""RoboTwin 2.0 tasks on the native SAPIEN ALOHA AgileX robot; no ROS dependencies.

Control follows RoboEnv's absolute-joint practice protocol: every 0.04 s frame
sets both arms' native joint drive targets, and the native normalized gripper
setter runs on each of the ten 250 Hz physics substeps. Upstream's evaluation
reset (setup, expert dry run, evaluation setup) and success checks are kept.
"""
from contextlib import contextmanager
from copy import deepcopy
import importlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import yaml

from kinex_sim.catalog import resolve
from kinex_sim.core.devices import spectator_views
from kinex_sim.project import project_root
from .assets import check_task
from .configurations.basic.configuration import Devices, CAMERAS, SUBSTEPS

# The seeds upstream's evaluation runs, by task, in order (tools/robotwin_seeds.py screens them).
SEEDS = Path(__file__).resolve().parents[1] / "seeds.json"


def native_seed(task, seed):
    """The native seed of upstream's evaluated episode `seed` of a task."""
    seeds = json.loads(SEEDS.read_text())["tasks"].get(task, {}).get("seeds", [])
    if not 0 <= int(seed) < len(seeds):
        raise ValueError(f"{task} has {len(seeds)} screened seeds; seed {seed} needs "
                         f"tools/robotwin_seeds.py --count {int(seed) + 1}")
    return seeds[int(seed)]

# Upstream's default evaluation size (eval_policy_xpolicylab.py test_num), which also caps an episode's instructions.
EVALUATION_EPISODES = 100
PHYSICS_DT = 1 / 250
SPECTATORS = (("third_person", "head_camera"), ("left_wrist", "left_camera"),
              ("right_wrist", "right_camera"))


def runtime():
    return project_root() / ".runtime/robotwin"


@contextmanager
def in_runtime():
    """RoboTwin resolves ./assets and its configs relative to the working directory."""
    root = runtime()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    previous = os.getcwd()
    os.chdir(root)
    try:
        yield root
    finally:
        os.chdir(previous)


def _yaml(path):
    return yaml.safe_load(Path(path).read_text())


def task_args(root, task_name, *, task_config="demo_clean", embodiment="aloha-agilex",
              planner="mplib_RRT"):
    """Upstream collect_data.py configuration assembly, with absolute embodiment paths."""
    configs = root / "env_cfg/task_config"
    args = _yaml(configs / f"{task_config}.yml")
    registry = _yaml(configs / "_embodiment_config.yml")
    robot_file = os.path.normpath(root / registry[embodiment]["file_path"])
    embodiment_config = _yaml(Path(robot_file) / "config.yml")
    # RoboEnv's device runtime plans the expert dry run with mplib, without cuRobo.
    embodiment_config["planner"] = planner
    args.update(left_robot_file=robot_file, right_robot_file=robot_file, dual_arm_embodied=True,
                left_embodiment_config=embodiment_config,
                right_embodiment_config=deepcopy(embodiment_config),
                embodiment_name=embodiment, task_name=task_name, save_path=None, save_data=False,
                collect_data=False, eval_video_save_dir=None, render_freq=0, save_freq=25,
                need_plan=True)
    args["camera"]["collect_wrist_camera"] = True
    args["data_type"].update(rgb=True, depth=True, qpos=True, endpose=True)
    return args


class RoboTwinSim(Devices):
    default_task = "handover_block"
    period = SUBSTEPS * PHYSICS_DT
    width, height = 320, 240

    def __init__(self, *, cameras=CAMERAS, max_steps=None, early_stop=False):
        self.cameras = tuple(cameras)
        # env is the native upstream task instance; task is its catalog name.
        self.max_steps = max_steps
        self.early_stop = early_stop
        self.env = None
        self.spectators, self._spectators, self._depth = (), {}, {}

    # Episode lifecycle ------------------------------------------------------------------

    def configure_spectators(self, width=960, height=720, views=None):
        self.spectators = spectator_views(SPECTATORS, width, height, views)

    def reset(self, task, seed, randomize=True):
        """Episode seed of upstream's evaluation: its seed-th evaluated scene, which the seed fully determines."""
        spec = resolve("robotwin", task=task)[2]
        check_task(runtime(), spec["native_task"])
        candidate = RoboTwinSim(cameras=self.cameras, max_steps=self.max_steps,
                                early_stop=self.early_stop)
        candidate.spectators = self.spectators
        # Native scene generation seeds process RNGs; a failed reset keeps the live
        # episode's future randomness.
        python_rng, numpy_rng = random.getstate(), np.random.get_state()
        try:
            candidate._initialize(spec, seed)
            if hasattr(self, "layout") and candidate.layout != self.layout:
                raise ValueError("reset cannot change the action layout")
        except BaseException:
            candidate.close()
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)
            raise
        self.close()
        self.__dict__.update(candidate.__dict__)

    def _initialize(self, spec, seed):
        self.task, self.seed = spec["native_task"], seed
        self.native_seed = native = native_seed(self.task, seed)
        with in_runtime() as root:
            # Upstream reads ./assets while importing its action utilities.
            importlib.import_module("envs.utils.action")
            task_class = getattr(importlib.import_module(f"envs.{self.task}"), self.task)
            args = task_args(root, self.task, task_config=spec.get("task_config", "demo_clean"),
                             embodiment=spec.get("embodiment", "aloha-agilex"))
            self.env = task_class()
            self.env.setup_demo(now_ep_num=seed, seed=native, is_test=True, **deepcopy(args))
            # Upstream's evaluation runs the expert once, then rebuilds the scene: the
            # dry run assigns attributes that some check_success methods read.
            episode_info = {"info": {}}
            try:
                episode_info = self.env.play_once()
                self.expert_error = None
            except Exception as error:
                self.expert_error = f"{type(error).__name__}: {error}"
            self.env.setup_demo(now_ep_num=seed, seed=native, is_test=True,
                                 **{**deepcopy(args), "eval_mode": True})
            self.description = {"instruction": self._instruction(root, args, episode_info, native)}
        # Device control records nothing through upstream's data-collection hook.
        self.env._take_picture = lambda: None
        scene_dt = float(self.env.scene.get_timestep())
        if not np.isclose(scene_dt, PHYSICS_DT, rtol=0, atol=1e-9):
            raise ValueError(f"RoboTwin control requires 250 Hz physics, got dt={scene_dt}")
        for camera in self.cameras:
            self._camera(camera)
        self._index()
        self.steps, self.done = 0, False
        self.initialization = {"native_seed": int(native)}
        # Upstream's evaluation first checks success within the first action, not at reset.
        self.success = False
        self.reward = float(self.success)
        if self.spectators:
            for view in self.spectators:
                self._open_spectator(view)
            self.render_spectators()

    def _instruction(self, root, args, episode_info, native):
        """The instruction upstream's evaluation gives its policy, drawn from the dry run's episode info. Upstream
        falls back to the task name when it can draw none; the episode refuses to start instead."""
        if str(root / "scripts") not in sys.path:
            sys.path.insert(0, str(root / "scripts"))
        evaluation = importlib.import_module("eval_policy_xpolicylab")
        instruction = evaluation.build_instruction(
            args, episode_info, evaluation.resolve_eval_instruction({}, args), EVALUATION_EPISODES, native)
        if instruction == args["task_name"]:
            raise RuntimeError(f"{args['task_name']} native seed {native}: no instruction can be drawn "
                               f"(expert dry run: {self.expert_error or 'no error'})")
        return instruction

    @property
    def time_s(self):
        return self.steps * self.period

    def step(self, action):
        if self.done:
            raise RuntimeError("episode is done")
        self.apply_targets(action)
        self.steps += 1
        self.env.take_action_cnt = self.steps
        self.reward = float(self.success)
        self.done = bool((self.max_steps and self.steps >= self.max_steps)
                         or (self.early_stop and self.success))

    # Spectators: independent SAPIEN cameras that follow the observation mounts ----------

    def _open_spectator(self, view):
        native = self._camera(view.source)
        camera = self.env.scene.add_camera(f"kinex_sim_spectator_{view.name}", view.width,
                                            view.height, 1., native.get_near(), native.get_far())
        k = native.get_intrinsic_matrix().copy()
        k[0] *= view.width / native.get_width()
        k[1] *= view.height / native.get_height()
        camera.set_perspective_parameters(native.get_near(), native.get_far(), k[0, 0], k[1, 1],
                                          k[0, 2], k[1, 2], k[0, 1])
        self._spectators[view.name] = (view, camera)

    def render_spectators(self):
        for view, camera in self._spectators.values():
            if view.source == "head_camera":
                pose = self._camera(view.source).get_global_pose()
            else:
                # Read the live wrist mount without updating task cameras.
                pose = getattr(self.env.robot, view.source).get_pose()
            camera.entity.set_pose(pose)
        self.env.scene.update_render()  # once for every view; each camera then takes its own picture
        frames = {}
        for name, (_, camera) in self._spectators.items():
            camera.take_picture()
            pixels = np.asarray(camera.get_picture("Color"))
            frames[name] = np.ascontiguousarray((np.clip(pixels[..., :3], 0, 1) * 255).astype(np.uint8))
        return frames

    def spectator_intrinsics(self, name):
        k = self._spectators[name][1].get_intrinsic_matrix()
        return float(k[0, 0]), float(k[1, 1]), float(k[0, 2]) - .5, float(k[1, 2]) - .5

    def measures(self):
        return {"native_seed": self.native_seed}

    def close(self):
        if self.env is not None:
            for _, camera in self._spectators.values():
                try:
                    self.env.scene.remove_camera(camera)
                except Exception:
                    pass
            try:
                self.env.close_env(clear_cache=False)
            except Exception:
                pass
            self.env = None
        self._spectators, self._depth = {}, {}
