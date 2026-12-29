"""RoboTwin 2.0 tasks on the native SAPIEN ALOHA AgileX robot; no ROS dependencies.

Control follows RoboEnv's absolute-joint practice protocol: every 0.04 s frame
sets both arms' native joint drive targets, and the native normalized gripper
setter runs on each of the ten 250 Hz physics substeps. Upstream's evaluation
setup (expert dry run followed by evaluation setup) and success checks are kept.
Both configurations track timed joint targets with their velocity. The goal
configuration also serves arm moves and gripper goals.
"""
from contextlib import contextmanager
from copy import deepcopy
import importlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import yaml

from kinex_sim.catalog import resolve
from kinex_sim.core import Backend
from kinex_sim.core.actions import ActionBackend
from kinex_sim.project import project_root
from .assets import check_task
from .configurations import select
from .configurations.basic.configuration import Devices, CAMERAS, SUBSTEPS
from .events import EXTRA_S, Event, scene_events


def seed_table(task_config="demo_clean", simulator="robotwin"):
    """The seeds upstream's evaluation runs under a task configuration, by task, in order (tools/robotwin_seeds.py
    screens them): seeds.json for Clean's demo_clean and seeds-<configuration>.json for another, such as Hard's
    demo_randomized and each of RoboTwin 2.0-Plus's."""
    directory = Path(__file__).resolve().parents[2] / simulator
    clean = simulator == "robotwin" and task_config == "demo_clean"
    return directory / ("seeds.json" if clean else f"seeds-{task_config}.json")


SEEDS = seed_table()


def native_seed(task, seed, task_config="demo_clean", simulator="robotwin"):
    """The native seed of upstream's evaluated episode `seed` of a task under a task configuration."""
    table = seed_table(task_config, simulator)
    seeds = json.loads(table.read_text())["tasks"].get(task, {}).get("seeds", []) if table.is_file() else []
    if not 0 <= int(seed) < len(seeds):
        option = "" if simulator == "robotwin" else f" --simulator {simulator}"
        option += "" if task_config == "demo_clean" else f" --task-config {task_config}"
        raise ValueError(f"{task} has {len(seeds)} screened {task_config} seeds; seed {seed} needs "
                         f"tools/robotwin_seeds.py --count {int(seed) + 1}{option}")
    return seeds[int(seed)]


def scene_context(task, env, root):
    """Public facts of an initialized scene that a harness's own goal wording names, from upstream's object
    descriptions: the objects a task's goal refers to and adjust_bottle's assigned arm; {} for other tasks. Each
    object is its raw name and the last of its seen descriptions."""
    def described(model, identifier):
        value = json.loads((root / "description/objects_description" / model / f"base{identifier}.json").read_text())
        return {"name": value["raw_description"], "description": value["seen"][-1]}

    if task == "scan_object":
        return {"object": described("112_tea-box", env.object_id), "scanner": described("024_scanner", env.scanner_id)}
    if task in {"put_object_cabinet", "place_object_scale", "place_object_stand"}:
        return {"object": described(env.selected_modelname, env.selected_model_id)}
    if task == "place_object_basket":
        return {"object": described(env.object_name, env.object_id)}
    if task == "adjust_bottle":
        side = "left" if env.qpose_tag == 0 else "right"
        return {"assigned_arm": side, "target_side": side, "bottle": described("001_bottle", env.model_id)}
    if task in {"place_a2b_left", "place_a2b_right"}:
        return {"objects": {role: described(getattr(env, f"selected_modelname_{role}"),
                                             getattr(env, f"selected_model_id_{role}")) for role in ("A", "B")}}
    return {}

# Upstream's default evaluation size (eval_policy_xpolicylab.py test_num), which also caps an episode's instructions.
EVALUATION_EPISODES = 100
PHYSICS_DT = 1 / 250


def runtime(simulator="robotwin"):
    return project_root() / ".runtime" / simulator


@contextmanager
def in_runtime(simulator="robotwin"):
    """RoboTwin resolves ./assets and its configs relative to the working directory."""
    root = runtime(simulator)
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
              planner="mplib_RRT", config_directory="env_cfg/task_config"):
    """Upstream collect_data.py configuration assembly, with absolute embodiment paths."""
    configs = root / config_directory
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


class RoboTwinSim(ActionBackend, Devices, Backend):
    # The catalog, generated tree and seed tables it runs, and the tree's directory of task configurations.
    simulator, config_directory = "robotwin", "env_cfg/task_config"
    default_task = "handover_block"
    period = SUBSTEPS * PHYSICS_DT
    width, height = 320, 240
    SPECTATORS = (("third_person", "head_camera"), ("left_wrist", "left_camera"),
                  ("right_wrist", "right_camera"))

    def __init__(self, *, cameras=CAMERAS, max_steps=None, early_stop=False, configuration=None):
        # goal: the goal configuration's module, or None for basic's standard devices.
        self.goal = select(configuration)
        self.actions = self.goal.ACTIONS if self.goal else ()
        self.cameras = tuple(cameras)
        # env is the native upstream task instance; task is its native name.
        self.max_steps = max_steps
        self.early_stop = early_stop
        self.env = self.event = None  # event: the change on the way that the scene option asks for.
        self.native_success = False
        self._spectators, self._depth = {}, {}

    # Episode lifecycle ------------------------------------------------------------------

    def load(self, task, seed, *, event=None):
        """Episode seed of upstream's evaluation: its seed-th evaluated scene, which the seed fully determines.
        ``event``: a change on the way (events.py), judged there."""
        spec = resolve(self.simulator, task=task)[2]
        if event is not None:
            events = scene_events(seed_table(spec["task_config"], self.simulator).with_name(
                f"events-{spec['task_config']}.json"), spec["native_task"], seed)
            if event not in events:
                raise ValueError(f"{task} seed {seed} has no event {event}: {', '.join(events) or 'none'}")
        check_task(runtime(self.simulator), spec)
        self.task, self.seed = spec["native_task"], seed
        self.native_seed = native = native_seed(self.task, seed, spec["task_config"], self.simulator)
        with in_runtime(self.simulator) as root:
            # Upstream reads ./assets while importing its action utilities.
            importlib.import_module("envs.utils.action")
            task_class = getattr(importlib.import_module(f"envs.{self.task}"), self.task)
            args = task_args(root, self.task, task_config=spec["task_config"],
                             embodiment=spec.get("embodiment", "aloha-agilex"),
                             config_directory=self.config_directory)
            # Upstream's evaluation sets eval_mode before its expert check. The mode selects the background
            # texture pool, and the pool's size shifts every later draw of the seed: only under it does the
            # dry run see the scene that is evaluated and that its instruction describes.
            args["eval_mode"] = True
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
            self.env.setup_demo(now_ep_num=seed, seed=native, is_test=True, **deepcopy(args))
            self.description = {"instruction": self._instruction(root, args, episode_info, native),
                                "context": scene_context(self.task, self.env, root)}
        # Device control records nothing through upstream's data-collection hook.
        self.env._take_picture = lambda: None
        scene_dt = float(self.env.scene.get_timestep())
        if not np.isclose(scene_dt, PHYSICS_DT, rtol=0, atol=1e-9):
            raise ValueError(f"RoboTwin control requires 250 Hz physics, got dt={scene_dt}")
        for camera in self.cameras:
            self._camera(camera)
        self._index()
        if self.goal:
            self.goal.index(self)
            self.executor = self.goal.GoalActions(self)
        self.steps, self.done = 0, False
        self.initialization = {"native_seed": int(native)}
        # Upstream's evaluation first checks success within the first action, not at the start.
        self.success = self.native_success = False
        self.reward = float(self.success)
        if event is not None:
            self.change(event, events[event])
        for view in self.spectators:
            self._open_spectator(view)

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

    def change(self, kind, entry):
        """This scene changes once on the way, and the episode has that much more time."""
        self.event = Event(self, kind, entry)
        if self.max_steps:
            self.max_steps += round(EXTRA_S / self.period)

    def step_commands(self, commands):
        """A timed trajectory moves between the two samples. Instant targets, holds and
        goal commands already have their new value at the start of the frame."""
        start = commands.action(self.time_s)
        self.step(commands.action(self.time_s + self.period), start=start)

    def step(self, action, *, start=None):
        if self.done:
            raise RuntimeError("episode is done")
        action = np.array(action, dtype=float)
        if self.executor is not None:
            self.executor.apply(action)
        self.apply_targets(action, start)
        self.steps += 1
        self.env.take_action_cnt = self.steps
        if self.event is None:
            self.success = self.native_success
        else:
            self.event.stepped()
            self.success = self.event.solved is not None
            if self.early_stop and self.event.over:
                self.stop = "failure", "done before the event came"
        self.reward = float(self.success)
        self.done = bool((self.max_steps and self.steps >= self.max_steps)
                         or (self.early_stop and (self.success or self.stop)))
        if self.executor is not None:
            self.executor.stepped()

    # The goal configuration's measures: the arms' tips and their grippers' TCPs ---------------------------------

    def tip_pose(self, group):
        return self.goal.tip_pose(self, group)

    def tcp_pose(self, group):
        return self.goal.tcp_pose(self, group)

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
        if self.event is None:
            return {"native_seed": self.native_seed}
        return {"native_seed": self.native_seed, "native_success": self.native_success, "event": self.event.record()}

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
