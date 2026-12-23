"""Synthetic position/scalar backend for shared conformance tests."""
import threading
import time
import numpy as np
from kinex_sim.core import Action, ActionLayout, Backend, CommandGroup
from kinex_sim.core.actions import ActionBackend, ActionExecutor, Refused, finished, running
from kinex_sim.core.devices import device_inventory


class ToyBackend(Backend):
    """A differently shaped backend: a reordered arm group and a scalar gripper."""
    layout = ActionLayout(("slide", "finger", "rotate"), (
        CommandGroup("axes", (2, 0), (-2., -3.), (2., 3.)),
        CommandGroup("finger", (1,), (-1.,), (1.,), scalar=True),
    ))
    devices = device_inventory(layout, {})
    default_task = "toy"
    cameras = ()
    reward = 0.
    period = 0.1

    def __init__(self, max_steps=None, early_stop=False):
        self.owner = threading.get_ident()
        self.max_steps, self.early_stop = max_steps, early_stop
        self.closed = False
        self.load("toy", 0)

    def load(self, task, seed):
        assert threading.get_ident() == self.owner
        if task not in ("toy", "succeeds", "fails", "stumbles", "hangs"):
            raise ValueError("unknown task")
        self.task, self.seed = task, seed
        self.description = {"instruction": f"Move the toy's axes ({task}, seed {seed})."}
        self.steps, self.done, self.success, self.stop = 0, False, False, None
        self.position = np.zeros(3)

    def state(self):
        assert threading.get_ident() == self.owner
        return self.position.copy(), np.zeros(3)

    def step(self, action):
        assert threading.get_ident() == self.owner
        if self.task == "fails" and self.steps == 1:
            raise FloatingPointError("the toy's physics failed")  # its second step
        self.position = action.copy()
        self.steps += 1
        self.success = self.task in ("succeeds", "hangs") and self.steps >= 2  # its goal holds from the second step
        if self.early_stop and self.task == "stumbles" and self.steps == 2:
            self.stop = ("failure", "toy_stumbled")  # a task failure of its own at its second step
        self.done = (self.max_steps is not None and self.steps >= self.max_steps
                     or self.early_stop and self.success or self.stop is not None)

    def close(self):
        assert threading.get_ident() == self.owner
        self.closed = True


class PositionsToy(ToyBackend):
    """A backend whose joint states carry positions alone, as an evaluator that observes no velocities serves."""
    joint_velocities = False


class FollowingToy(ToyBackend):
    """The toy as a backend that follows joint trajectories with their velocities: each step's rates are kept."""
    follows_trajectories = True

    def step(self, action, rates=None):
        self.rates = rates
        super().step(action)


class SlowCameraToy(ToyBackend):
    """A backend whose cameras sample twice per simulated second, as an expensive renderer's would."""
    camera_rate_hz = 2.


class SlowToy(ToyBackend):
    """A backend whose steps take half a second, and the third of its "hangs" task an hour, in native code that turns an
    interrupt into an error of its own, as numba does."""

    def step(self, action):
        try:
            time.sleep(3600. if self.task == "hangs" and self.steps == 2 else .5)
        except BaseException as error:
            raise SystemError("returned a result with an exception set") from error
        super().step(action)


class CameraToy(ToyBackend):
    """The toy with an RGB-D camera that renders a constant scene."""
    devices = device_inventory(ToyBackend.layout, {"camera": "top"}, depth=("camera",))

    def intrinsics(self, source):
        return 4, 2, 2., 2., 2., 1.

    def render(self, source):
        assert threading.get_ident() == self.owner
        return np.zeros((2, 4, 3), np.uint8)

    def render_depth(self, source):
        assert threading.get_ident() == self.owner
        return np.ones((2, 4), np.float32)


class DepthToy(CameraToy):
    """The toy whose camera is RGB, or RGB-D in its depth configuration."""

    def __init__(self, max_steps=None, early_stop=False, configuration=None):
        if configuration not in (None, "depth"):
            raise ValueError(f"the toy has no configuration {configuration!r}")
        self.devices = device_inventory(ToyBackend.layout, {"camera": "top"},
                                        depth=("camera",) if configuration else ())
        super().__init__(max_steps, early_stop)


class LensToy(CameraToy):
    """The camera toy rendering through a lens: HandsOn's head camera lens on a 64 x 48 image."""
    distortion = {"top": (0.00646656053141, -0.0479530096054, -0.000352804054273, -0.000104829683551,
                          0.0332237109542)}

    def intrinsics(self, source):
        return 64, 48, 40., 40., 31.5, 23.5

    def render(self, source):
        assert threading.get_ident() == self.owner
        return np.zeros((48, 64, 3), np.uint8)

    def render_depth(self, source):
        assert threading.get_ident() == self.owner
        return np.ones((48, 64), np.float32)


class PoseToy(ToyBackend):
    """A planar arm commanded by its tip pose: joints x and y place the tip at (x, y, 0), unrotated."""
    layout = ActionLayout(("x", "y"), (CommandGroup("reach", (0, 1), (-2., -2.), (2., 2.), tip="tip"),))
    devices = device_inventory(layout, {})

    def load(self, task, seed):
        super().load(task, seed)
        self.position, self.commanded = np.array([.5, -.5]), []

    def state(self):
        assert threading.get_ident() == self.owner
        return self.position.copy(), np.zeros(2)

    def step(self, action, poses):
        assert threading.get_ident() == self.owner
        pose = poses["reach"]
        self.commanded.append(pose)
        if pose is not None:  # its controller moves the tip to the target, within its reach
            self.position = np.clip(pose[:2], -2., 2.)
        self.steps += 1

    def tip_pose(self, group):
        assert threading.get_ident() == self.owner and group == "reach"
        return np.r_[self.position, 0., 0., 0., 0., 1.]


class TipActions(ActionExecutor):
    def prepare(self, operation, goal):
        if operation.endswith("/home"):
            return np.array([.5, -.5])
        if not {"x", "y"} <= set(goal):
            raise Refused("a goal needs a tip pose")
        return np.array([goal["x"], goal["y"]])

    def advance(self, operation, target, before=None):
        arm = operation.partition("/")[0]
        joints = self.sim.JOINTS[arm]
        tip = self.sim.position[joints]
        gap = target - tip
        distance = np.linalg.norm(gap)
        command = tip + gap * min(1., .1 / max(distance, 1e-9))
        if distance < 1e-9:
            return self._finish(arm, True, "reached")
        if before is not None and np.allclose(tip, before[joints]):
            return self._finish(arm, False, "stalled")
        if np.linalg.norm(command) > 1.5:
            return self._finish(arm, False, "the tip pose is beyond the 1.5 m reach")
        return running({arm: command}, {"x": float(command[0]), "y": float(command[1])})

    def interrupt(self, operation, target, reason):
        return self._finish(operation.partition("/")[0], False, reason)

    def _finish(self, arm, success, text):
        tip = self.sim.position[self.sim.JOINTS[arm]]
        return finished(success, {arm: tip}, {"message": text, "x": float(tip[0])})


class PairPoseToy(ActionBackend, PoseToy):
    """Two planar arms, left and right, as joint groups that take joint targets and, by Json actions of this
    backend's own, goals: move steps an arm's tip 0.1 m a step to a goal's {x, y}, and home to where it started. A
    step leaving an arm's 1.5 m reach ends the goal, and the tips cannot pass a wall at x = 1.2, where a goal stalls."""
    layout = ActionLayout(("x", "y", "x", "y"), tuple(
        CommandGroup(name, indices, (-2., -2.), (2., 2.), tip="tip", joint_targets=True)
        for name, indices in (("left", (0, 1)), ("right", (2, 3)))))
    devices = device_inventory(layout, {})
    actions = tuple(Action(arm, name, "custom_interfaces/action/Json") for arm in ("left", "right") for name in ("move", "home"))
    JOINTS = {"left": slice(0, 2), "right": slice(2, 4)}

    def load(self, task, seed):
        super().load(task, seed)
        self.position = np.array([.5, -.5, .5, -.5])
        self.executor = TipActions(self)

    def state(self):
        return self.position.copy(), np.zeros(4)

    def tip_pose(self, group):
        return np.r_[self.position[self.JOINTS[group]], 0., 0., 0., 0., 1.]

    def step(self, action):
        assert threading.get_ident() == self.owner
        before, self.position = self.position, np.array(action, dtype=float)
        self.executor.apply(self.position)
        self.position[::2] = np.minimum(self.position[::2], 1.2)
        self.steps += 1
        self.done = self.max_steps is not None and self.steps >= self.max_steps
        self.executor.stepped(before=before)


class SceneToy(ToyBackend):
    """Selects scenes in its own terms: a layout, which load takes as a keyword and the record states."""

    def load(self, task, seed, *, layout=0):
        super().load(task, seed)
        self.scene_layout = layout

    def measures(self):
        return {"layout": self.scene_layout}
