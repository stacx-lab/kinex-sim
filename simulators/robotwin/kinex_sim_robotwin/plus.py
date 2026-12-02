"""RoboTwin 2.0-Plus: RoboTwin's backend on the pinned Plus tree, with Plus's evaluation instructions and the
observations its configurations perturb (sensor noise, lighting, camera, background, objects, robot state)."""
import importlib
import sys

import numpy as np

from .backend import EVALUATION_EPISODES, RoboTwinSim, in_runtime

# Upstream Plus's script/eval_policy.py: its configuration's language.mode selects the instruction pool.
LANGUAGE_MODES = {"seen", "r1", "r2", "r3", "r1r2r3", "language_plus"}
POOLS = {"r1": ("r1_distraction",), "r2": ("r2_commonsense",), "r3": ("r3_reasoning",),
         "r1r2r3": ("r1_distraction", "r2_commonsense", "r3_reasoning"),
         "language_plus": ("r1_distraction", "r2_commonsense", "r3_reasoning")}


def language_mode(args):
    language = args.get("language", {})
    mode = language.get("mode", "seen") if isinstance(language, dict) else "seen"
    return mode if mode in LANGUAGE_MODES else "seen"


class RoboTwinPlusSim(RoboTwinSim):
    simulator = "robotwin-plus"
    config_directory = "task_config"
    default_task = "handover-block-aloha-agilex-clean"

    def _initialize(self, spec, seed):
        # All cameras of a control step share one native observation.
        self._observation_step, self._observation = None, None
        super()._initialize(spec, seed)

    def _instruction(self, root, args, episode_info, native):
        """The instruction upstream Plus's evaluation gives its policy after the evaluation setup: drawn from the
        dry run's seen descriptions, or, for the language configurations, from the task's R1/R2/R3 pools."""
        if str(root / "description/utils") not in sys.path:
            sys.path.insert(0, str(root / "description/utils"))
        language = importlib.import_module("generate_episode_instructions")
        mode = language_mode(args)
        if mode == "seen":
            results = language.generate_episode_descriptions(args["task_name"], [episode_info["info"]],
                                                             EVALUATION_EPISODES)
            return str(np.random.choice(results[0]["seen"]))
        plus = language.load_plus_instructions(args["task_name"])
        return str(np.random.choice(sum((plus.get(key, []) for key in POOLS[mode]), [])))

    def render(self, camera):
        """The camera's RGB as upstream Plus's policy sees it (get_obs), with its configuration's perturbations.
        Reading several cameras at one control step neither resamples sensor noise nor advances native RNGs."""
        if camera not in self.cameras:
            raise KeyError(camera)
        if self._observation_step != self.steps:
            with in_runtime(self.simulator):
                self._observation = self.env.get_obs()["observation"]
            self._observation_step = self.steps
        return np.ascontiguousarray(self._observation[camera]["rgb"]).copy()
