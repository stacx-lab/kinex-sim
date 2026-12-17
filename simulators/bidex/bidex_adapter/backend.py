"""BiDex-100 on dual Franka FR3v2 or Astribot S1 arms with Sharpa hands; no ROS dependencies.

A reset replays one episode of upstream's leaderboard evaluator (bidex/eval/run_leaderboard_eval.py
and vector_rollout.py:_start_next_episode): the ID task with a recorded working pose from the
evaluation H5, or the __ood task with its scene, layout, distractors, object scales and camera
extrinsics, then a 1 s settle with the robot pinned. Every control step (25 Hz) passes the 58 joint
targets to BiDexEnv's joint mode unchanged, as the evaluator's joint ControlAdapter does, so MuJoCo's
actuators bound them; its latched subtask tracking judges success, and the episode record adds the
evaluator's progress score. An early-stop run ends at the first success, where the evaluator ends an
episode; BiDex has no failure that ends one.
"""
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")


from kinex_sim.catalog import resolve
from kinex_sim.core.devices import spectator_views
from kinex_sim.core.mujoco_rendering import refresh
from kinex_sim.project import project_root
from .assets import check_task
from .episodes import CAMERAS, episode
from .configurations.basic.configuration import Devices

OBJECT_OFFSET_M = 0.05  # run_leaderboard_eval's --ood-object-offset default
SPECTATORS = (("third_person", "head"), ("left_wrist", "left_wrist"), ("right_wrist", "right_wrist"))


def instruction(task):
    """The task's instruction. An Instruction_Following task whose instruction the evaluator switches at a
    control step (its language_schedule) gets every segment at once, in order."""
    schedule = getattr(task, "language_schedule", None) or []
    return " ".join(segment["text"] for segment in schedule) if schedule else task.language


class BiDexSim(Devices):
    default_task = "Generalization/put_apple_in_white_bowl"
    period = 1 / 25  # BiDexEnv's control_freq_hz; a reset reads the episode's own

    def __init__(self, *, max_steps=None, early_stop=False):
        self.max_steps = max_steps
        self.early_stop = early_stop
        self.stop = None  # BiDex ends no episode at a failure; done with success names a success
        self.cameras = tuple(CAMERAS.values())
        self.env = self._loaded = self._spectator = None
        self.spectators = ()

    def configure_spectators(self, width=960, height=720, views=None):
        self.spectators = spectator_views(SPECTATORS, width, height, views)

    def reset(self, task, seed, randomize=True):
        """The seeded evaluator episode; randomize has no effect."""
        native = resolve("bidex", task=task)[2]["native_task"]
        check_task(project_root() / ".runtime/bidex", native)
        candidate = BiDexSim(max_steps=self.max_steps, early_stop=self.early_stop)
        candidate.spectators = self.spectators
        try:
            candidate._initialize(native, seed)
            if hasattr(self, "layout") and candidate.layout != self.layout:
                raise ValueError("reset cannot change the action layout")
        except BaseException:
            candidate.close()
            raise
        self.close()
        self.__dict__.update(candidate.__dict__)

    def _initialize(self, native, seed):
        from bidex import BiDexEnv
        from bidex.eval import ood, run_leaderboard_eval as evaluator
        from bidex.eval.scoring import subtask_weights_from_task

        suite, name = native.split("/")
        variant = name.endswith("__ood")
        name = name.removesuffix("__ood")
        eval_seed, index = episode(seed, variant)
        self.task, self.seed, key = native, seed, (suite, name, eval_seed)
        self._episode = {"eval_seed": eval_seed, "episode": index}
        # OOD: the episode's camera extrinsics are in the loaded task's _ood_camera_plan, which BiDexEnv applies.
        self._loaded, _, offset = evaluator.load_task_for_domain(
            suite, name, "out_of_domain" if variant else "in_domain", eval_seed,
            evaluator.stable_task_hash(suite, name), episode=index if variant else None)
        self.env = env = BiDexEnv(self._loaded, control_mode="joint", cameras=list(self.cameras),
                                  seed=ood.episode_seed(*key, index if variant else 0, "environment"))
        env.reset(seed=ood.episode_seed(*key, index, "environment"))
        if variant:
            ood.resample_distractors(env, env.task, ood.episode_rng(*key, index, "placement"))
            if offset:  # only a task without an __ood variant, which no catalog task is
                ood.object_offset(env, env.task, ood.episode_rng(*key, index, "object_offset"), OBJECT_OFFSET_M)
        else:
            poses = evaluator.load_collection_init_states(suite, name)
            if not poses.size:
                raise RuntimeError(f"no recorded ID robot poses for {suite}/{name}")
            draw = ood.episode_rng(*key, index, "id.collection_init").integers(0, poses.shape[0])
            evaluator.restore_state_from_collection(env, poses[int(draw)])
        env.settle(1.0)
        self.period = 1 / env.control_freq
        self._weights = subtask_weights_from_task(self._loaded)
        self._index()
        env._init_renderer()
        if env.renderer is None:
            raise RuntimeError("BiDex-100 cannot render its cameras")
        if self.spectators:
            from kinex_sim.core.mujoco_rendering import SpectatorRenderer
            self._spectator = SpectatorRenderer(env.model, env.data, self.spectators,
                                                options=env._scene_option)
            self._spectator.capture()
        self.steps, self.done, self.success, self.reward = 0, False, False, 0.
        self.description = {"instruction": instruction(self._loaded)}

    @property
    def time_s(self):
        return self.steps * self.period

    def step(self, action):
        if self.done:
            raise RuntimeError("episode is done")
        reward, _, info = self.apply_targets(action)
        refresh(self.env.model, self.env.data)
        self.steps += 1
        self.reward, self.success = float(reward), bool(info["success"])
        # Upstream's max_seconds never ends an episode before its horizon; without a step limit neither ends it.
        limited = bool(self.max_steps) and (self.steps >= self.max_steps or info["timed_out"])
        self.done = bool(limited or (self.early_stop and self.success))

    def measures(self):
        """The evaluator's progress score, 0-100: the weights of the subtasks credited now."""
        from bidex.eval.scoring import episode_score
        return {"score": episode_score(self.env._subtask_tracker.status()["subtasks"],
                                       self._weights)["score"], **self._episode}

    def render_spectators(self):
        return self._spectator.capture()

    def spectator_intrinsics(self, name):
        return self._spectator.intrinsics(name)

    def close(self):
        if self._spectator is not None:
            self._spectator.close()
            self._spectator = None
        if self.env is not None:
            self.env.close()
            self.env = None
        # The OOD scene upstream generates beside the LIBERO scenes (run_leaderboard_eval._close_eval_env).
        scene = Path(getattr(self._loaded, "scene", ""))
        if scene.name.startswith("ood_scene_"):
            scene.unlink(missing_ok=True)
        self._loaded = None
