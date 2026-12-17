"""One ABC episode: upstream env, state, scoring, and camera rendering. No ROS."""

import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402

from kinex_sim.core.devices import spectator_views
from kinex_sim.core.mujoco_rendering import refresh
from .assets import require_assets
from .scoring import supplemental_evaluator
from .configurations.basic.configuration import Devices


def world_seed(seed):
    """Upstream's evaluation seed for world `seed`: abc_minimal's SimEvalConfig.seed + world index
    (eval_policy.py: rollout_worlds)."""
    from abc_minimal.config import SimEvalConfig
    return SimEvalConfig.seed + int(seed)


def rollout_stop(task_eval):
    """Where abc_minimal's evaluator ends a rollout early (eval_policy.py: rollout_over): a task that reports
    ever_failed, such as ball_tray_balancing, at its failure; any other at its first success."""
    if "ever_failed" in task_eval:
        if not task_eval["ever_failed"]:
            return None
        detail = [name for name, value in (("ball_dropped", task_eval.get("ball_dropped")),
                                           ("ball_left_tray", task_eval.get("inside_tray") is False)) if value]
        return "failure", ", ".join(detail) or "ever_failed"
    return ("success", None) if task_eval.get("ever_success") else None


class AbcSim(Devices):
    default_task = "put_plastic_bottles_in_bin"

    def __init__(self, *, cameras=("top", "left", "right"), width=640, height=480,
                 max_steps=None, early_stop=False):
        self.cameras = tuple(cameras)
        self.width, self.height = width, height
        self.max_steps = max_steps
        self.early_stop = early_stop
        self.env = self._renderer = None
        self._spectator = self._supplemental = self.stop = None
        self._task_eval = {}
        self.spectators = ()

    def configure_spectators(self, width=960, height=720, views=None):
        self.spectators = spectator_views((("third_person", "top"), ("wrist", "left"), ("right_wrist", "right")),
                                          width, height, views)

    def reset(self, task, seed, randomize=True):
        """Reset as upstream's evaluator resets world `seed`, with its world seed."""
        import abc_sim

        spec = abc_sim.get_task_spec(task)
        native = world_seed(seed)
        require_assets(Path(abc_sim.__file__).resolve().parents[1], spec.name, spec.env_task)
        env = abc_sim.make_env(
            task=spec.name,
            render_cameras=False,
            max_episode_steps=self.max_steps,
            terminate_on_success=False,  # early stop follows the evaluator's rollout_over instead
            # inhand_transfer samples its object when the env is built.
            **({"seed": native} if spec.env_task == "inhand_transfer" else {}),
        )
        candidate = AbcSim(cameras=self.cameras, width=self.width, height=self.height,
                           max_steps=self.max_steps, early_stop=self.early_stop)
        candidate.spectators = self.spectators
        candidate.env, candidate.task, candidate.seed, candidate.world_seed = env, spec.name, seed, native
        candidate.initialization = {"world_seed": int(native)}
        try:
            env.reset(seed=native, randomize=randomize)
            # The prompt upstream's evaluator gives its policy: the task's, or the one its randomizer drew for the
            # world seed, without the "sim " tag of the checkpoint's training mixture. multi_drawer_search's runtime
            # advances it target by target ("find the <label>"); the agent gets every target at once, in order.
            sequence = (env.task_runtime_debug_state() or {}).get("target_sequence")
            candidate.description = {"instruction": ", then ".join(f"find the {target['label']}" for target in sequence)
                                     if sequence else env.prompt}
            missing = [c for c in self.cameras
                       if mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, c) < 0]
            if missing:
                raise ValueError(f"unknown cameras: {missing}")
            candidate.period = float(env.model.opt.timestep) * env._control_decimation
            candidate.steps, candidate.done, candidate.stop = 0, False, None
            candidate._index(env.model)
            if hasattr(self, "layout") and candidate.layout != self.layout:
                raise ValueError("reset cannot change the action layout")
            # Upstream lacks evaluators for four tasks; judge-only rules fill them in.
            candidate._supplemental = supplemental_evaluator(spec.name, env.model)
            candidate._refresh()
            candidate._evaluate()
            if candidate.spectators:
                from kinex_sim.core.mujoco_rendering import SpectatorRenderer
                candidate._spectator = SpectatorRenderer(env.model, env.data, candidate.spectators)
                # Validate capture before replacing a live episode.
                candidate._spectator.capture()
        except BaseException:
            candidate.close()
            raise
        # Adopt only after every initialization stage succeeds; a failed reset
        # leaves the old environment, renderer, indices and score intact.
        self.close()
        self.__dict__.update(candidate.__dict__)

    def measures(self):
        return {"world_seed": self.world_seed}

    def _score(self, info):
        info = info or {}
        self._task_eval = info
        self.reward = float(info.get("reward", 0.0))
        self.success = bool(info.get("success", False))

    def _evaluate(self, info=None):
        if self._supplemental is not None:
            self._score(self._supplemental.evaluate(self.env.data))
        elif info is not None and "task_eval" in info:
            self._score(info["task_eval"])
        elif info is None:
            result = self.env.evaluate_task()
            self._score(result.to_info(squeeze=True) if result is not None else None)

    def _refresh(self):
        refresh(self.env.model, self.env.data)

    @property
    def time_s(self):
        return float(self.env.data.time)

    def step(self, action):
        if self.done:
            raise RuntimeError("episode is done")
        _, _, terminated, truncated, info = self.apply_targets(action)
        self.steps += 1
        self._refresh()
        self._evaluate(info)
        if self.early_stop:
            # Upstream lacks an evaluator for the supplemental tasks; their judge-only success ends them.
            self.stop = (rollout_stop(self._task_eval) if self._supplemental is None else
                         ("success", None) if self.success else None)
        self.done = bool(terminated or truncated or self.stop)

    def close(self):
        if self._spectator is not None:
            self._spectator.close()
            self._spectator = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self.env is not None:
            self.env.close()
            self.env = None

    def render_spectators(self):
        return self._spectator.capture()

    def spectator_intrinsics(self, name):
        return self._spectator.intrinsics(name)
