"""Backend contract. Importing it requires neither ROS nor a simulator."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from .devices import CAMERA_RATE_HZ, DeviceSpec, SpectatorView


@dataclass(frozen=True)
class CommandGroup:
    """A named vector or scalar endpoint mapped into the native action.

    A velocity group is a mobile base: it commands body velocities in its own
    units and expires to zero; its feedback is odometry, not a hold target.
    A pose group names the tip link of a joint device that takes pose targets:
    the tip's pose in the device base, [x, y, z, qx, qy, qz, qw], which the
    simulator's own Cartesian control executes. Its feedback stays joint positions,
    and its limits bound nothing it is commanded. A tip with joint_targets is a
    joint group that reports its tip's measured pose. Without targets, the group's
    device serves no target topic: only its backend's actions command it; so too a velocity group
    without targets, a base its backend's actions drive. A joint group with keep_target stops at
    its applied target, as a gripper (a scalar group) does, not at its measured positions: a hand
    whose measured posture at a contact would loosen what it holds.
    """

    name: str
    indices: tuple[int, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    scalar: bool = False
    velocity: bool = False
    tip: str | None = None
    joint_targets: bool = False
    targets: bool = True
    keep_target: bool = False

    @property
    def pose_control(self) -> bool:
        """Pose commands travel separately from the joint vector, whether sent by a topic or an action."""
        return self.tip is not None and not self.joint_targets


@dataclass(frozen=True)
class Action:
    """A ROS action a backend executes for a device: `<device>/<name>`, of the action type it names."""

    device: str
    name: str
    type: str


@dataclass(frozen=True)
class ActionLayout:
    """Action and feedback channel order, partitioned into named groups.

    Commands are positions in feedback units, so a measured state is a valid
    hold target. Joint names are unique within a group; separate devices may
    share native names such as joint1. A velocity group's channels are the
    planar odometry pose (x, y, yaw) and body twist (vx, vy, wz). A pose group's
    channels carry no command: its tip pose target travels in step's poses.
    """

    joint_names: tuple[str, ...]
    groups: tuple[CommandGroup, ...]

    def __post_init__(self):
        if not self.joint_names or not all(self.joint_names):
            raise ValueError("joint names must be nonempty")
        if len({g.name for g in self.groups}) != len(self.groups):
            raise ValueError("command group names must be unique")
        indices = []
        for group in self.groups:
            if (not group.name or not group.indices
                    or len(group.indices) != len(group.lower)
                    or len(group.indices) != len(group.upper)
                    or (group.scalar and len(group.indices) != 1)
                    or (group.velocity and (group.scalar or len(group.indices) != 3))
                    or (group.tip is not None and (not group.tip or group.scalar or group.velocity))
                    or (group.joint_targets and group.tip is None)
                    or (group.keep_target and (group.scalar or group.velocity or group.pose_control))
                    or not all(0 <= i < len(self.joint_names) for i in group.indices)):
                raise ValueError(f"invalid command group: {group.name}")
            if len({self.joint_names[i] for i in group.indices}) != len(group.indices):
                raise ValueError(f"joint names must be unique within {group.name}")
            lo, hi = np.asarray(group.lower), np.asarray(group.upper)
            if np.isnan(lo).any() or np.isnan(hi).any() or (lo > hi).any():
                raise ValueError(f"invalid limits: {group.name}")
            indices.extend(group.indices)
        if sorted(indices) != list(range(len(self.joint_names))):
            raise ValueError("groups must partition the action indices exactly once")


class SimulatorBackend(Protocol):
    """Created, loaded, stepped, rendered and closed only on the main thread. A backend inherits Backend, which holds
    the defaults of what it leaves out.

    An instance is one episode: the world loads the launch's task, seed and scene
    options into it once, then steps it. A failed load is a failed launch, whose
    backend the world closes. Every step advances exactly one `period`.

    A simulator that selects scenes in its own terms, such as RoboCasa's kitchen
    layout and style ids, names them in its manifest's scene_options; a launch
    passes those it gives to load as keyword arguments, which the backend checks
    and defaults. The seed selects everything the scene options do not.

    A simulator that serves alternative device sets, such as RoboDojo's RGB-D
    cameras, names them in its manifest's configurations; a launch that selects
    one creates the backend with configuration=NAME, and the backend serves that
    configuration's devices, as its rigs' configurations/NAME describe them. A
    backend without configurations is never given one.

    A backend whose native command is not a position, such as a gripper
    direction, converts the position target inside step().

    A backend sets done at its step limit, if it has one, and, when created with
    early_stop, also where its simulator's own evaluator ends an episode, such as
    a success or a task failure. It then names that stop in `stop`, a pair of the
    record's reason ("success" or "failure") and a native cause or None; `stop`
    stays None otherwise, so done without it is the step limit ("timeout"). A
    backend whose only early stop is success may leave `stop` unset: done with
    success then names it.

    A backend whose layout has pose groups is stepped as step(action, poses):
    poses maps each pose group to its tip's target pose in the device base,
    [x, y, z, qx, qy, qz, qw], or to None until the group's first command. Its
    tip_pose(group) returns the measured tip pose there, which a stop holds and
    a group's first trajectory starts from.

    A backend that sets follows_trajectories is also stepped with rates, as
    step(action, rates=rates): rates maps each joint group whose trajectory
    moved its target over the step to the target's mean velocity over it, for
    drives that take a trajectory's velocity with its positions. A group that
    holds a target, or took one at once, is absent.

    A backend with a joint group that has a tip has tip_pose(group).

    The device inventory, layout and observation methods determine the
    standard topics. A group with targets=False omits its target topic.

    Optionally, actions lists the ROS actions the backend executes. For each
    <device>/<name>, the world calls start(operation, goal) and end(operation,
    reason), and reads goals[operation] after either call and after each step.
    kinex_sim.core.actions.ActionBackend supplies these through the episode's
    ActionExecutor. In step, call executor.apply on writable targets before
    physics and executor.stepped after measurements update.

    Each report gives status (None, then "succeeded" or "aborted"), feedback
    and result (message fields or None), and commands by group for the next
    step or final hold. The world replaces goals and topic targets by group.
    For custom_interfaces/action/Json the fields are the objects the messages
    carry, with "message" in the result giving the action's own message.

    Optionally, services lists the (device, name) pairs of the Json services the
    backend answers for its devices, `<device>/<name>`: call(operation, request)
    takes the request's object and returns the reply's, at once and without a
    step, such as the plan of a move; a ValueError says why there is none.

    Optionally, effort_groups names the command groups whose joint_state carries
    effort, and efforts() returns each channel's measured effort, in the layout's
    order, NaN where there is none. Optionally, grasped maps a gripper's group to
    whether its fingers hold something now, which its device publishes as `grasped`.
    Optionally, joint_velocities False keeps velocities out of every joint_state, positions alone, for an
    evaluator whose policies observe no velocities.

    Optionally, camera_rate_hz sets how many times per simulated second a
    subscribed camera renders (default 30), for a simulator whose renders are
    expensive. A new subscriber still gets a frame at once.

    Optionally, distortion maps a camera to the OpenCV Brown-Conrady lens
    (k1, k2, p1, p2, k3) its images render through, as its evaluator renders
    them; a camera it does not name renders as an undistorted pinhole. The
    camera's CameraInfo carries it, the world node serves its geometry,
    unproject and project operations (kinex_sim.core.lens), and its rig's
    profile states the same lens (tools/robots/rigs.py: camera).

    Optionally, measures() returns the backend's own measures of the episode as
    JSON fields, such as BEHAVIOR's q_score; the episode record adds them.

    max_steps is the episode's step limit, given at construction (a stepped launch gives its catalog task's,
    upstream's evaluation horizon); None, as in a realtime run, means the episode has none, so no native time
    limit ends it either. Optionally, after the load, initialization holds what the backend resolved for the
    episode from its task, seed and scene options, such as the kitchen a RoboCasa seed picked; `kinex-sim
    describe` states it.

    After the load, description holds the instructions upstream's evaluator gives
    its policy for the episode: {"instruction": text}, plus any further text it
    gives under its own name, such as RoboDojo's detailed_instruction. Optionally,
    its context holds public scene facts the instructions refer to, such as the
    object descriptions RoboTwin states, not instruction text. The world
    node logs it and `kinex-sim describe` reads it back (kinex_sim.runtime.description).
    """

    default_task: str
    layout: ActionLayout
    devices: tuple[DeviceSpec, ...]
    cameras: tuple[str, ...]
    period: float
    time_s: float
    task: str
    seed: int
    steps: int
    max_steps: int | None
    done: bool
    reward: float
    success: bool
    stop: tuple[str, str | None] | None
    spectators: tuple[SpectatorView, ...]
    description: dict[str, object]
    follows_trajectories: bool

    def __init__(self, *, max_steps, early_stop): ...
    def load(self, task: str, seed: int, **scene) -> None: ...
    def state(self) -> tuple[np.ndarray, np.ndarray]: ...
    def step(self, action: np.ndarray) -> None: ...
    # A camera's image size and pinhole: width, height, fx, fy, cx, cy (ROS pixel centers).
    def intrinsics(self, camera: str) -> tuple: ...
    def render(self, camera: str) -> np.ndarray: ...
    # RGB-D cameras only: float32 (H, W) metres along the optical axis; 0 or nonfinite is invalid.
    def render_depth(self, camera: str) -> np.ndarray: ...
    # Spectator views at width x height; with `views`, only the named ones (the others cost nothing).
    def configure_spectators(self, width: int, height: int, views: list[str] | None = None) -> None: ...
    # One RGB frame of every configured view at the current state, by name: a backend renders them together.
    def render_spectators(self) -> dict[str, np.ndarray]: ...
    def spectator_intrinsics(self, name: str) -> tuple: ...
    def close(self) -> None: ...


class Backend:
    """What a SimulatorBackend that says nothing else has."""
    SPECTATORS = ()  # the (name, source) of every spectator view it offers
    spectators = actions = services = effort_groups = ()
    initialization, distortion, grasped = {}, {}, {}
    max_steps = stop = None
    finalizes = False
    follows_trajectories = False
    joint_velocities = True
    camera_rate_hz = CAMERA_RATE_HZ

    @property
    def time_s(self):
        return self.steps * self.period

    def measures(self):
        return {}

    def configure_spectators(self, width=960, height=720, views=None):
        self.spectators = tuple(SpectatorView(name, source, width, height) for name, source in self.SPECTATORS
                                if views is None or name in views)
