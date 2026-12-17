"""HandsOn tasks on the bimanual ROKAE AR5 rig with Wuji hands; runs in the native worker.

Isaac Sim 5.1 needs Python 3.11, so the world node proxies this class through
kinex_sim.core.worker. A launch's seed i is the task's candidate i of upstream's
handson-eval-v1 protocol, run at its public seed (handson_adapter.seeds). A reset replays the
PhysX branch of upstream's official evaluator (handson/evaluation/native.py:run_episode)
at that seed: the frozen task contract, the seeded setting, native construction,
reset, the stable-origin settle gate and the seeded instruction, whose prompt is the task
description and whose receipt PROMPT.json stays in the run directory. Every 1/30 s step passes upstream's own command: each arm's palm pose
target, which upstream's EEF52 actions command (the <side>_palm_link world pose), and the
hand's absolute joint targets. The task's own arm IK, palm-pose limits and guards, hand
slewing and success and failure predicates apply; an arm not yet commanded is upstream's idle.
An early-stop run ends where the evaluator ends a trial (evaluation/rollout.py): at its
first success, or at a task failure the native environment or the evaluator reports.

Cameras render through upstream's three-view capture as the evaluator renders them: the
task's camera profile, with the head camera's calibrated lens, and the episode's drawn mount
offsets (handson_adapter.configurations.basic.cameras).
"""
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from kinex_sim.catalog import resolve
from kinex_sim.core.devices import spectator_views
from .configurations.basic.cameras import CAMERAS, camera_seed, contract, distortion, offsets
from .seeds import native_seed
from .configurations.basic.configuration import Devices, SIDES

SPECTATORS = (("third_person", "head_camera"), ("left_wrist", "left_camera"),
              ("right_wrist", "right_camera"))
# Each path-traced pass renders every enabled render product completely; frames reach an
# annotator a pass or more later. Upstream's capture renders six passes per view.
RENDER_PASSES, SPECTATOR_PASSES = 6, 2
# Native info entries whose names contain these explain a failure (failure_reason, ycb01_failure_reason, ...).
FAILURE_INFO = ("fail", "reason")


class ResetRejected(RuntimeError):
    """Upstream rejected a reset before its episode began (RecordingOriginStabilityError): its protocol skips such a
    candidate, and the next one takes its trial. Deterministic for a task and candidate on one machine."""


def hydra_texture(product):
    """A render product's HydraTexture, as upstream's role_render_products finds it."""
    from omni.replicator.core.scripts.utils.viewport_manager import ViewportManager
    manager = ViewportManager()
    return manager._hydra_textures.get(manager._context, product).hydra_texture


def activate_cameras(task):
    """The task's camera contract, active for the episode."""
    from handson.evaluation import camera_contracts
    value = contract(task)
    camera_contracts._active.set(value)  # authors the lens and checks it in render_probe, as use(task) does
    return value


def failure_cause(cause, info):
    """A task failure's cause and the native info of its step that explains it: set scalar entries whose names
    contain fail or reason, such as "native_failed: ycb01_failure_reason=ball_or_hand_touched_gate"."""
    detail = [f"{key}={str(value)[:200]}" for key, value in info.items()
              if key != "failed" and any(word in key for word in FAILURE_INFO)
              and isinstance(value, (str, bool, int, float)) and value is not False and value != ""]
    return cause + (": " + ", ".join(detail) if detail else "")


def native_stop(returned, reason, timed_out):
    """Where the evaluator ends a trial after a step (rollout.py): None to go on, else the record's reason and
    cause. A step that succeeds is a success, as the evaluator scores its info["succeed"], also when it fails."""
    info = returned["info"]
    if info.get("succeed"):
        return "success", None
    if reason not in (None, "native_terminated", "native_truncated"):
        return "failure", reason  # an evaluator rule, such as t11's direct hand contact
    if info.get("failed"):
        return "failure", failure_cause("native_failed", info)
    if reason == "native_terminated" and not timed_out:
        # t17 publishes the frame's failed over the latched one, so its trial can end with neither flag.
        return "failure", failure_cause("native_terminated", info)
    return None


class HandsOnSim(Devices):
    default_task = "t24_place_ball_in_bowl"
    period = 1 / 30
    # A three-view capture costs seconds, so a subscribed camera renders twice per simulated second, not at 30 Hz.
    camera_rate_hz = 2.
    # The leaderboard's policies observe joint positions, never velocities (leaderboard/README.md, rule 5).
    joint_velocities = False

    def __init__(self, *, max_steps=None, early_stop=False, configuration=None):
        # v14 adds client files only. Both configurations use the same native devices.
        if configuration not in (None, "basic", "v14"):
            raise ValueError(f"Unknown HandsOn configuration {configuration!r}")
        self.max_steps = max_steps
        self.early_stop = early_stop
        self.cameras = tuple(CAMERAS)
        self.env = self.task = self.stop = self.native_seed = self._tracker = self._frames = self._temporary = None
        self.spectators, self._spectators = (), {}

    def configure_spectators(self, width=960, height=720, views=None):
        self.spectators = spectator_views(SPECTATORS, width, height, views)

    # Episode lifecycle ------------------------------------------------------------------

    def reset(self, task, seed, randomize=True):
        """The task's candidate seed, as the official evaluator builds it; randomize has no effect. Upstream may
        reject its reset: ResetRejected. Isaac hosts one episode per process.
        """
        if self.env is not None:
            raise ValueError("a HandsOn worker serves one episode; start another run for another")
        import torch  # noqa: F401  torch's libgomp needs static TLS that Kit's plugins would exhaust
        from handson.evaluation import backends, native, setting_runtime, task_contracts
        from handson.evaluation.cameras import install_launcher, install_native_camera_creation
        from handson.evaluation.goals import bind
        from handson.sim.isaaclab.abc_collection_env import HandsOnABCIsaacLabEnv
        from handson.tasks.registry import TASKS
        from kinex_sim.core.gpu import single_gpu

        self.task, self.seed = resolve("handson", task=task)[2]["native_task"], seed
        self.native_seed = public = native_seed(self.task, seed)
        # Upstream's receipts and PROMPT.json stay with a managed run; tests use a temporary directory.
        run = os.environ.get("KINEX_SIM_RUN_DIR")
        if not run:
            self._temporary = tempfile.TemporaryDirectory(prefix="kinex-sim-handson-")
            run = self._temporary.name
        self._out = out = Path(run) / "handson"
        out.mkdir(parents=True)
        self._adapter = TASKS[self.task].evaluation_adapter()
        contract = task_contracts.configure(self.task)  # replaces every HANDSON_* variable
        backends.configure("physx")
        os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
        os.environ.update(HANDSON_BACKGROUND_MODE="off", HANDSON_ISAACLAB_CACHE=str(out / "scene-cache"),
                          HANDSON_ISAACLAB_DEFER_CAMERA_RENDER="0",
                          HANDSON_ISAACLAB_REQUIRE_REAL_RECORDING_CAMERAS="1",
                          HANDSON_ISAACSIM_RENDERER_GPU=str(single_gpu()))
        self._contract = activate_cameras(self.task)
        lenses = {camera: distortion(self._contract["cameras"][role]) for camera, role in CAMERAS.items()}
        self.distortion = {camera: d for camera, d in lenses.items() if d is not None}
        install_launcher("physx")
        install_native_camera_creation(HandsOnABCIsaacLabEnv)
        self._adapter.prepare_cameras()
        task_contracts.install_native_trace(self.task, out)
        self._adapter.prepare(out)
        selection = setting_runtime.prepare(self.task, public, out)
        setting_runtime.configure_solver(selection)
        reset_seed = selection["seeds"]["reset"] if selection else public
        # The episode's camera draw, as run_episode seeds render_probe.
        self._camera_seed = selection["seeds"]["camera"] if selection else public
        assert self._camera_seed == camera_seed(self.task, public)
        self._offsets = offsets(self.task, self._camera_seed)
        try:
            self.env, self._wrapped, _ = native.construct(self.task, reset_seed, selection=selection)
            env = self.env
            if not env._cameras:
                env._init_recording_cameras()
            observation, info = env.reset(seed=reset_seed)
            task_contracts.initialize(env, self._wrapped, observation, info, contract, out)
        except Exception as error:
            # Upstream's protocol skips a candidate whose reset raises this before the episode begins
            # (leaderboard.py: attempt_state); any other error is an error.
            if type(error).__name__ == "RecordingOriginStabilityError":
                phase = (getattr(error, "diagnostics", None) or {}).get("failure_phase") or "unspecified phase"
                raise ResetRejected(f"upstream rejects the reset of {self.task} seed {seed} ({phase}), a candidate "
                                    f"its protocol skips; launch seed {seed + 1}: {str(error)[:300]}") from error
            raise
        # Upstream's instruction receipt, which also holds the goal and must stay the judge's; the agent gets its prompt.
        language = bind(env, self.task, public)
        (out / "PROMPT.json").write_text(json.dumps(language, indent=2) + "\n")
        self.description = {"instruction": language["prompt"]}
        if self._adapter.spec.force_scoring:  # t10 scores support, lift and hold; force is diagnostic
            from handson.evaluation.carton import install
            self._tracker = install(env, out / "CARTON_RAW_FORCE_000")
        self.period = float(env._control_dt)
        env._time_limit = self.max_steps * self.period if self.max_steps else math.inf
        self.initialization = {"native_seed": int(public)}
        env.hz = 0  # the world paces wall time; upstream would sleep to 30 Hz
        self._index()
        # Arm pose targets are palm poses in the arm base (link0), which Isaac places in the world here.
        self._base = {side: self._body(side, f"link0_{side}") for side in SIDES}
        self.steps, self.done, self.success, self.reward = 0, False, False, 0.
        if self.spectators:
            self._open_spectators()

    @property
    def time_s(self):
        return self.steps * self.period

    def step(self, action, poses):
        """action: the hands' joint targets; poses: each arm's palm pose target in its base, or None."""
        if self.done:
            raise RuntimeError("episode is done")
        command = self.apply_targets(action, poses)
        _, _, terminated, truncated, info = self.env.step(command)
        self.steps += 1
        self.success = bool(info.get("succeed"))
        self.reward = float(self.success)
        if self.early_stop:
            returned = dict(terminated=terminated, truncated=truncated, info=info)
            self.stop = native_stop(returned, self._adapter.terminal_reason(returned, env=self.env),
                                    bool(self.max_steps) and self.steps >= self.max_steps)
        self.done = bool(self.max_steps and self.steps >= self.max_steps) or self.stop is not None

    def measures(self):
        return {"native_seed": self.native_seed}

    # Spectators: separate USD cameras and render products at the observation mounts.

    def _open_spectators(self):
        import omni.replicator.core as rep
        from pxr import UsdGeom
        for view in self.spectators:
            source = UsdGeom.Camera(self._camera(view.source)._sensor_prims[0].GetPrim())
            path = f"/World/KinexSimSpectators/{view.name}"
            camera = UsdGeom.Camera.Define(self.env._stage, path)
            aperture = source.GetHorizontalApertureAttr().Get()
            camera.GetHorizontalApertureAttr().Set(aperture)
            camera.GetVerticalApertureAttr().Set(aperture * view.height / view.width)
            camera.GetFocalLengthAttr().Set(source.GetFocalLengthAttr().Get())
            camera.GetClippingRangeAttr().Set(source.GetClippingRangeAttr().Get())
            product = rep.create.render_product(path, (view.width, view.height), force_new=True)
            # A spectator renders only during its own capture. Attached while disabled, its annotator
            # keeps its render var across toggles (upstream's prepare_toggle_safe_annotators).
            texture = hydra_texture(product.path)
            texture.set_updates_enabled(False)
            rgb = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
            rgb.attach(product)
            self._spectators[view.name] = (view, camera, UsdGeom.Xformable(camera).AddTransformOp(),
                                           texture, rgb)

    def _mount(self, camera):
        """A view's OpenGL world pose, as upstream's capture places it: nominal mount and drawn offset."""
        from handson.eef52 import measured_palm_pose
        from handson.evaluation.cameras import pose_matrix
        spec = self._contract["cameras"][CAMERAS[camera]]
        if camera == "head_camera":
            return np.asarray(spec["nominal_world_pose_opengl"]) @ self._offsets[camera]
        pose, _ = measured_palm_pose(self.env, camera.removesuffix("_camera"))
        return (pose_matrix(pose[:3], pose[3:]) @ np.asarray(spec["nominal_camera_to_palm_opengl"])
                @ self._offsets[camera])

    def render_spectators(self):
        """Each view in passes of its own: sharing them between views measured no faster here."""
        return {name: self._render_spectator(name) for name in self._spectators}

    def _render_spectator(self, name):
        from handson.evaluation.cameras import role_render_products
        from pxr import Gf
        view, _, transform, texture, rgb = self._spectators[name]
        transform.Set(Gf.Matrix4d(self._mount(view.source).T.tolist()))
        # Only this view renders. Wrist views hide the wrist's own obstructions, as upstream's capture does.
        roles = role_render_products(self.env._cameras).values()
        for role in roles:
            role.set_updates_enabled(False)
        texture.set_updates_enabled(True)
        self.env._set_wrist_obstructions_hidden(view.source != "head_camera")
        try:
            for passes in range(1, RENDER_PASSES + 1):
                self.env._sim.render()
                frame = np.asarray(rgb.get_data())
                if passes >= SPECTATOR_PASSES and frame.shape[:2] == (view.height, view.width):
                    break
        finally:
            self.env._set_wrist_obstructions_hidden(False)
            texture.set_updates_enabled(False)
            for role in roles:
                role.set_updates_enabled(True)
        return np.ascontiguousarray(frame[..., :3])

    def spectator_intrinsics(self, name):
        view, camera = self._spectators[name][:2]
        fx = camera.GetFocalLengthAttr().Get() * view.width / camera.GetHorizontalApertureAttr().Get()
        return fx, fx, (view.width - 1) / 2., (view.height - 1) / 2.

    def close(self):
        self._spectators = {}
        if self._tracker is not None:
            self._tracker.close()
            self._tracker = None
        # Closing the SimulationApp ends this process, so files go first: the episode's converted
        # scene (about 0.5 GB) is needed only while it runs.
        if self._temporary is not None:
            self._temporary.cleanup()
            self._temporary = None
        elif self.env is not None:
            shutil.rmtree(self._out / "scene-cache", ignore_errors=True)
        if self.env is not None:
            self._wrapped.close()  # also closes the SimulationApp the environment launched
            self.env = self._wrapped = None
