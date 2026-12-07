"""Official RoboCasa kitchens with the PandaOmron. By default, the basic configuration: a joint-position arm and
torso on absolute targets and grip targets, on topics, as in v10, basic with a library in the workspace. The goals
configuration runs upstream's own composite controller, its OSC_POSE arm and delta torso, and the hexashell
configuration commands those controllers by HexaShell's goals (kinex_sim_robocasa.goals); no ROS dependencies.

In the goals configuration the arm and gripper take goals, as RoboDojo's do (kinex_sim.core.goals): the arm's move
steps the gripper's TCP to a pose, each step's waypoint a flange pose that upstream's OSC_POSE tracks, and the
gripper's grasp and release run the fingers until they stop. Every camera is RGB-D: depth registered to its image."""
import os
import random

os.environ.setdefault('MUJOCO_GL', 'egl')

import mujoco as mj  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from kinex_sim.catalog import resolve
from kinex_sim.core import Action, ActionLayout, CommandGroup, goals
from kinex_sim.core.devices import device_inventory, spectator_views
from kinex_sim.project import project_root
from .assets import check_task

OPTICAL = np.diag([1., -1., -1.])
ROBOT = 'PandaOmron'
CAMERAS = {'robot0_agentview_left': 'camera_left', 'robot0_agentview_right': 'camera_right',
           'robot0_eye_in_hand': 'camera_wrist'}
SPECTATORS = (('third_person', 'robot0_agentview_left'), ('wrist', 'robot0_eye_in_hand'))
# The arm's device base, which is also OSC's reference frame (its robot0_right_center site), and its flange.
ARM_BASE, FLANGE = 'robot0_link0', 'robot0_right_hand'
# The standard devices are basic's, so no configuration is basic. Upstream's composite controller runs in goals and
# hexashell, which commands it by its own goals, for every actuator; basic and v10 replace the arm's with absolute
# joint positions.
CONFIGURATIONS = (None, 'basic', 'goals', 'hexashell', 'v10')
# Those that run as basic: the standard devices, basic by name, and v10, basic's devices with a library in the
# workspace.
BASIC = (None, 'basic', 'v10')
# The gripper's TCP, its rig's gripper/tcp: robosuite's gripper0_right_eef, fixed in the flange's frame.
TCP = 'gripper0_right_eef'
FINGERS = ('gripper0_right_finger_joint1', 'gripper0_right_finger_joint2')
# The devices' goals are free-form: each action's profile description states its objects.
JSON = 'custom_interfaces/action/Json'
# The openings the fingers settle at under a full command, as fractions of their travel: about 1.2 mm short of
# each finger's stop (measured: 0.001 m closed and 0.0387 m open of 0.04 m).
FINGER_SPAN = (.03, .96)
# The most steps a move goal may take, its default: upstream's OSC covers about a third of a waypoint per 0.05 s
# step, so a goal has 3 s rather than RoboDojo's 24 steps.
MOVE_STEPS = 60
# Upstream's create_env(split=...) presets (robocasa/utils/env_utils.py:86-104), passed to the kitchen unchanged so
# that the seed selects the kitchen, objects and the rest exactly as upstream does. No split passes nothing, as
# create_env(split=None) does: every kitchen and object.
SPLITS = {'target': {'obj_instance_split': 'target', 'layout_and_style_ids': [(i, i) for i in range(1, 11)]},
          'pretrain': {'obj_instance_split': 'pretrain', 'layout_ids': -2, 'style_ids': -2},
          'all': {'obj_instance_split': None, 'layout_ids': -3, 'style_ids': -3}}
# A layout or style id given replaces the split's; one not given ranges over the split's group, as upstream's
# collect_demos --layout/--style does (robocasa/scripts/collect_demos.py:449-466).
GROUPS = {'target': -1, 'pretrain': -2, 'all': -3, None: None}
KITCHEN_IDS = range(1, 61)  # upstream's layout and style ids (LayoutType, StyleType)


def kitchen_arguments(split=None, layout_id=None, style_id=None):
    """The kitchen's upstream constructor arguments for a split and optional layout and style ids, checked."""
    if split is not None and split not in SPLITS:
        raise ValueError(f'split must be one of {", ".join(SPLITS)}, not {split!r}')
    for name, value in (('layout_id', layout_id), ('style_id', style_id)):
        if value is not None and (type(value) is not int or value not in KITCHEN_IDS):
            raise ValueError(f'{name} must be an upstream id in 1-60, not {value!r}')
    arguments = dict(SPLITS.get(split, {}))
    if layout_id is None and style_id is None:
        return arguments
    arguments.pop('layout_and_style_ids', None)
    group = GROUPS[split]
    arguments.update(layout_ids=group if layout_id is None else layout_id,
                     style_ids=group if style_id is None else style_id)
    return arguments


def excluded(task, env, layout_id, style_id):
    """Why a task has no kitchen left to build: the layout or style it excludes."""
    reasons = [f'{kind} {value} (it excludes {kind}s {sorted(set(ids))}; pass another --{kind}-id)'
               for kind, value, ids in (('layout', layout_id, env.EXCLUDE_LAYOUTS),
                                        ('style', style_id, env.EXCLUDE_STYLES))
               if value in ids]
    return f'{task} excludes ' + (' and '.join(reasons) or 'every kitchen these scene options allow')


def controller_config(configuration=None):
    """Upstream's composite controller as its create_env loads it (default_pandaomron.json): OSC_POSE arm and
    JOINT_POSITION torso on delta input, native base velocity and gripper. The basic configuration, the default,
    and v10 replace the arm's with JOINT_POSITION.

    Both joint parts start with native delta input, so the zero actions with which a
    kitchen settles during reset hold the initial posture; in basic, reset then makes them absolute.
    """
    from robosuite.controllers import load_composite_controller_config, load_part_controller_config
    config = load_composite_controller_config(controller=None, robot=ROBOT)
    if configuration in BASIC:
        parts = config['body_parts']
        parts['right'] = {**load_part_controller_config(default_controller='JOINT_POSITION'),
                          'gripper': parts['right']['gripper']}
    return config


def matrix(pose):
    """[x, y, z, qx, qy, qz, qw] as a float64 4x4 transform."""
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = Rotation.from_quat(pose[3:]).as_matrix(), pose[:3]
    return result


def pose_of(transform):
    """A 4x4 transform as [x, y, z, qx, qy, qz, qw]."""
    return np.r_[transform[:3, 3], Rotation.from_matrix(transform[:3, :3]).as_quat()]


def placement(element):
    """A MuJoCo body's or site's world pose as a float64 4x4 transform."""
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = element.xmat.reshape(3, 3), element.xpos
    return result


def normalized(controller, change):
    """The input a part controller's scale_action maps to change; its clip stays upstream's per-step limit."""
    low, high, out_low, out_high = (controller.input_min, controller.input_max,
                                    controller.output_min, controller.output_max)
    return (change - (out_high + out_low) / 2) * (high - low) / (out_high - out_low) + (high + low) / 2


class RoboCasaSim:
    default_task = 'PickPlaceCounterToCabinet'
    period = 1 / 20

    def __init__(self, *, cameras=tuple(CAMERAS), width=256, height=256,
                 max_steps=None, early_stop=False, configuration=None):
        if configuration not in CONFIGURATIONS:
            raise ValueError(f'RoboCasa has no configuration {configuration!r}')
        self.configuration = configuration
        self.basic, self.hexa = configuration in BASIC, configuration == 'hexashell'
        self.cameras, self.width, self.height = tuple(cameras), width, height
        self.max_steps = max_steps
        self.early_stop = early_stop
        self.env = self._depth = self._spectator = self._goals = None
        self.spectators = ()
        self.goals = {}
        self.arm_base = ARM_BASE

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
    def actions(self):
        """Basic's devices take topics, so none; in goals the arm's move and the gripper's grasp and release, and
        in hexashell every actuator its own goals."""
        if self.hexa:
            from .goals import Goals
            return tuple(Action(*operation.split('/'), JSON) for operation in Goals.OPERATIONS)
        return () if self.basic else (Action('arm', 'move', JSON), Action('gripper', 'grasp', JSON),
                                       Action('gripper', 'release', JSON))

    @property
    def devices(self):
        cameras = {CAMERAS[camera]: camera for camera in self.cameras}
        # RGB as upstream's evaluation observes, with depth registered to each image.
        return device_inventory(self.layout, cameras, depth=tuple(cameras))

    def configure_spectators(self, width=960, height=720, views=None):
        self.spectators = spectator_views(SPECTATORS, width, height, views)

    def reset(self, task, seed, randomize=True, *, split=None, layout_id=None, style_id=None):
        """Upstream's split and seed determine the episode as create_env(split=..., seed=...) does: the seed picks
        the kitchen from the split's, its objects, their placements, the base pose and the instruction. A layout or
        style id given overrides the split's."""
        spec = resolve('robocasa', task=task)[2]
        kitchen_arguments(split, layout_id, style_id)  # checked before anything is built
        scene = {'split': split, 'layout_id': layout_id, 'style_id': style_id}
        check_task(project_root() / '.runtime/robocasa', spec['native_task'])
        candidate = RoboCasaSim(cameras=self.cameras, width=self.width, height=self.height,
                                max_steps=self.max_steps,
                                early_stop=self.early_stop, configuration=self.configuration)
        candidate.spectators = self.spectators
        # Kitchen generation also draws from process RNGs; a failed reset keeps the
        # live episode's future randomness.
        python_rng, numpy_rng = random.getstate(), np.random.get_state()
        try:
            candidate._initialize(spec, seed, scene)
            if hasattr(self, 'layout') and candidate.layout != self.layout:
                raise ValueError('reset cannot change the action layout')
        except BaseException:
            candidate.close()
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)
            raise
        self.close()
        self.__dict__.update(candidate.__dict__)
        if self._goals is not None:  # the goals read this backend, not the candidate that built them
            self._goals.sim = self._goals.arm.sim = self._goals.base.sim = self

    def _initialize(self, spec, seed, scene):
        import robocasa  # noqa: F401  (registers the kitchen environments)
        import robosuite

        self.task, self.seed = spec['native_task'], seed
        random.seed(seed)
        np.random.seed(seed)
        self.env = robosuite.make(
            self.task, robots=ROBOT, controller_configs=controller_config(self.configuration), has_renderer=False,
            has_offscreen_renderer=True, use_camera_obs=False, camera_names=list(self.cameras),
            camera_widths=self.width, camera_heights=self.height, camera_depths=False,
            ignore_done=True, translucent_robot=False, seed=seed, **kitchen_arguments(**scene))
        # Upstream drops the task's excluded layouts and styles from the kitchens it may build; no kitchen is built
        # until the first reset, so an excluded one fails here at no cost.
        if not self.env.layout_and_style_ids:
            raise ValueError(excluded(self.task, self.env, scene['layout_id'], scene['style_id']))
        self.env.reset()
        # Measurements and frames describe the current state, not the last substep's start.
        self.env.sim.forward()
        for camera in (*self.cameras, *(v.source for v in self.spectators)):
            if mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_CAMERA, camera) < 0:
                raise ValueError(f'unknown camera: {camera}')
        self._index()
        # In goals and hexashell every controller stays as upstream's reset leaves it.
        if self.basic:
            self._basic()
        self._depth = self._depth_renderer()
        self.goals, self._active = {}, {}  # each action's goal as the world reads it, and those that execute
        self._grip_rate = 0.
        self._origin = self.data.xpos[self._base].copy(), self.data.xmat[self._base].reshape(3, 3).copy()
        if self.hexa:
            self._hexashell()
        self.steps, self.done, self.success, self.reward = 0, False, False, 0.
        meta = self.env.get_ep_meta()
        # The kitchen the seed picked, or the one the ids pinned.
        self.scene = {'split': scene['split'], 'layout_id': meta['layout_id'], 'style_id': meta['style_id']}
        self.initialization = dict(self.scene)
        # The language instruction upstream's episode metadata gives its policy.
        self.description = {'instruction': meta['lang']}
        if self.spectators:
            from kinex_sim.core.mujoco_rendering import SpectatorRenderer
            context = self.env.sim._render_context_offscreen
            self._spectator = SpectatorRenderer(self.model, self.data, self.spectators,
                                               restore_context=context.gl_ctx, options=context.vopt)
            self._spectator.capture()

    def _basic(self):
        """The basic configuration's start, once the kitchen has settled under native zero-delta holds: absolute
        joint goals from now on, and the integrated gripper command seeded from the fingers so stop holds them."""
        for part in ('right', 'torso'):
            self.robot.part_controllers[part].input_type = 'absolute'
        gripper = self.robot.part_controllers['right_gripper']
        fingers = self.data.qpos[gripper.qpos_index]
        self.robot.gripper['right'].current_action = np.clip(
            2 * (fingers - gripper.actuator_min) / (gripper.actuator_max - gripper.actuator_min) - 1, -1, 1)

    def _hexashell(self):
        """The hexashell configuration's start: upstream's controllers as its reset leaves them, and the goals that
        command them from now on."""
        from .goals import Goals
        site = placement(self.data.site(self.robot.part_controllers['right'].ref_name))
        # The grip site OSC tracks, in gripper/tcp and in the flange: both fixed.
        self.tcp_in_site = np.linalg.inv(placement(self.data.body(TCP))) @ site
        self.flange_in_site = np.linalg.inv(placement(self.data.body(FLANGE))) @ site
        self._fingers = [(int(self.model.jnt_qposadr[j]), int(self.model.jnt_dofadr[j]))
                         for j in (self.model.joint(name).id for name in FINGERS)]
        self._goals = Goals(self)
        self.goals = self._goals.goals

    def _depth_renderer(self):
        """Pixel-center depth from a separate single-sample context; RGB keeps native antialiasing."""
        if not self.cameras:
            return None
        quality = self.model.vis.quality
        samples, quality.offsamples = quality.offsamples, 0
        try:
            return mj.Renderer(self.model, height=self.height, width=self.width)
        finally:
            quality.offsamples = samples

    def _index(self):
        parts, model = self.robot.part_controllers, self.model
        joints = {name: [model.joint(j).name for j in parts[name].joint_index]
                  for name in ('right', 'torso', 'base')}
        self._qpos = [int(model.jnt_qposadr[j]) for name in ('right', 'torso')
                      for j in parts[name].joint_index]
        self._qvel = [int(model.jnt_dofadr[j]) for name in ('right', 'torso')
                      for j in parts[name].joint_index]
        self._base = model.body(self.robot.robot_model.base.root_body).id
        arm, torso = (model.jnt_range[parts[name].joint_index] for name in ('right', 'torso'))
        low, high = parts['base'].control_limits
        # Basic takes joint and grip targets on topics. In goals the arm's goals command poses of its flange, which
        # upstream's OSC executes, and the gripper's its grip. In hexashell every device takes its goals, and none
        # targets on a topic.
        tip = None if self.basic else 'flange'
        others = not self.hexa
        self.layout = ActionLayout((*joints['right'], 'gripper', *joints['torso'], *joints['base']), (
            CommandGroup('arm', tuple(range(7)), tuple(arm[:, 0]), tuple(arm[:, 1]), tip=tip, targets=self.basic),
            CommandGroup('gripper', (7,), (-1.,), (1.,), scalar=True, targets=self.basic),
            CommandGroup('torso', (8,), tuple(torso[:, 0]), tuple(torso[:, 1]), targets=others),
            CommandGroup('base', (9, 10, 11), tuple(low), tuple(high), velocity=True, targets=others)))
        if tip:
            # The grip site OSC tracks (the gripper's tcp), fixed in the flange's frame, and where the last target
            # put it.
            self._grip = np.linalg.inv(self._in_arm_base('body', FLANGE)) @ self._in_arm_base(
                'site', parts['right'].ref_name)
            self._site = None
            # The TCP that move goals steer, fixed in the flange's frame.
            self._tool = np.linalg.inv(self._in_arm_base('body', FLANGE)) @ self._in_arm_base('body', TCP)
            self._motion = type('Motion', (goals.Motion,), {'radius': float(np.linalg.norm(self._tool[:3, 3])),
                                                            'MAX_STEPS': MOVE_STEPS})

    def _in_arm_base(self, kind, name):
        """A body's or site's measured pose in the arm base as a float64 4x4 transform."""
        return np.linalg.inv(placement(self.data.body(ARM_BASE))) @ placement(getattr(self.data, kind)(name))

    def tip_pose(self, group):
        """The measured flange, robosuite's robot0_right_hand, in the arm base: [x, y, z, qx, qy, qz, qw]."""
        pose = self._in_arm_base('body', FLANGE)
        return np.r_[pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_quat()]

    def tcp_pose(self, group='arm'):
        """The measured pose of the gripper's TCP (gripper/tcp) in the arm base, which the arm's goals move."""
        return pose_of(matrix(self.tip_pose(group)) @ self._tool)

    def _flange(self, tcp):
        """The flange pose that puts the TCP at tcp, both in the arm base."""
        return pose_of(matrix(tcp) @ np.linalg.inv(self._tool))

    def opening(self):
        """The fingers' measured opening, a fraction of their travel: 0 touching, 1 at their stops."""
        gripper = self.robot.part_controllers['right_gripper']
        low, high = gripper.actuator_min, gripper.actuator_max
        fractions = (self.data.qpos[gripper.qpos_index] - low) / (high - low)  # finger 1 opens up, finger 2 down
        return float(np.clip((fractions[0] + 1 - fractions[1]) / 2, 0., 1.))

    # Goals ------------------------------------------------------------------------------

    def start(self, operation, goal):
        if self.hexa:
            return self._goals.start(operation, goal)
        group, name = operation.split('/')
        self._active.pop(operation, None)
        arm = name == 'move'
        try:
            active = (goals.motion(goal, self.tcp_pose(), self._motion) if arm
                      else goals.grip(name, goal, FINGER_SPAN))
        except ValueError as error:  # it commands nothing: the device goes on as it was
            self.goals[operation] = {'status': 'aborted', 'feedback': None, 'commands': {},
                                     'result': {'stop_reason': 'invalid', 'message': str(error)}}
            return
        self._active[operation] = active
        self._follow(operation)

    def end(self, operation, reason):
        if self.hexa:
            return self._goals.end(operation, reason)
        active = self._active.pop(operation, None)
        if active is not None:
            self._end(operation, active, 'ended', reason)

    def _command(self, group, active):
        """What a goal commands its group: the arm's flange pose, or the gripper's grip joint (+1 closed)."""
        return list(active.command) if group == 'arm' else [1. - 2. * active.command[0]]

    def _end(self, operation, active, reason, text=None):
        """Report a goal that has ended. The arm holds its goal's last waypoint if it succeeded, else its measured
        flange pose; the gripper keeps its goal's command, as a grip does."""
        group, done = operation.partition('/')[0], active.succeeded(reason)
        if group == 'arm' and not done:
            active.command = self.tip_pose(group)
        result = active.result(reason, text)
        result.pop('recovered', None)  # without IK, a move never seeks a reachable pose near its goal
        self.goals[operation] = {'status': 'succeeded' if done else 'aborted', 'feedback': None,
                                 'commands': {group: self._command(group, active)}, 'result': result}

    def _follow(self, operation):
        """Judge a goal by what it measures, the TCP's pose or the fingers' opening, and command its next step,
        the arm's waypoint as a flange pose, or end it. Without IK, a pose the arm cannot reach stalls."""
        group, name = operation.split('/')
        active, arm = self._active[operation], name == 'move'
        reason = active.observe(self.tcp_pose() if arm else self.opening())
        if reason is None:
            if arm:
                active.command = self._flange(active.reference())
            self.goals[operation] = {'status': None, 'result': None, 'feedback': active.feedback(),
                                     'commands': {group: self._command(group, active)}}
            return
        del self._active[operation]
        self._end(operation, active, reason)

    def _arm(self, pose, desired):
        """The OSC_POSE input for a flange pose target in the arm base, OSC's frame: the delta of the grip site
        it puts, which upstream applies as a policy's. In upstream's arm mode the delta is from where the site is
        now; in its base mode (desired), which moves the previous goal, from the previous target. Zero, upstream's
        idle, while the arm has had no command."""
        if pose is None:
            return np.zeros(6)
        osc = self.robot.part_controllers['right']
        site = matrix(pose) @ self._grip
        reference = self._site if desired and self._site is not None else self._in_arm_base('site', osc.ref_name)
        self._site = site
        return normalized(osc, np.r_[site[:3, 3] - reference[:3, 3],
                                     Rotation.from_matrix(site[:3, :3] @ reference[:3, :3].T).as_rotvec()])

    def _torso(self, target):
        """The JOINT_POSITION delta input that moves the torso's goal from the measured lift to target."""
        torso = self.robot.part_controllers['torso']
        return normalized(torso, np.atleast_1d(target) - self.data.qpos[torso.qpos_index])

    # The hexashell configuration's measurements ---------------------------------------------

    def to_odom(self):
        """The transform from MuJoCo's world to base/odom, the base's frame where the episode started."""
        position, rotation = self._origin
        result = np.eye(4)
        result[:3, :3], result[:3, 3] = rotation.T, -rotation.T @ position
        return result

    def finger_width(self):
        """The gap between the finger pads' joints (m): 0 touching, 0.08 open."""
        (one, _), (two, _) = self._fingers
        return float(self.data.qpos[one] - self.data.qpos[two])

    def finger_speed(self):
        (_, one), (_, two) = self._fingers
        return float(abs(self.data.qvel[one] - self.data.qvel[two]))

    @property
    def effort_groups(self):
        """The arm's joint_state carries its motors' torques in the hexashell configuration."""
        return ('arm',) if self.hexa else ()

    def efforts(self):
        """Each channel's measured effort: the arm's motor torques (N m), NaN elsewhere."""
        return np.r_[self._goals.arm.torques(), np.full(len(self.layout.joint_names) - 7, np.nan)]

    @property
    def grasped(self):
        """Whether the gripper's fingers hold something, as its goals found and its width since says."""
        return {'gripper': bool(self._goals.holding)} if self._goals is not None else {}

    @property
    def time_s(self):
        return self.steps * self.period

    def measures(self):
        """The episode's split and the kitchen it built, as its record states them."""
        return dict(self.scene)

    def _odometry(self):
        """Base pose relative to its episode-start pose, and its body-frame twist."""
        position, rotation = self._origin
        offset = rotation.T @ (self.data.xpos[self._base] - position)
        relative = rotation.T @ self.data.xmat[self._base].reshape(3, 3)
        twist = np.empty(6)
        mj.mj_objectVelocity(self.model, self.data, mj.mjtObj.mjOBJ_XBODY, self._base, twist, 1)
        return np.r_[offset[:2], np.arctan2(relative[1, 0], relative[0, 0])], twist[[3, 4, 2]]

    def state(self):
        """Arm and torso joints, the integrated gripper command (-1 open, +1 closed), and
        the base odometry pose (x, y, yaw) and twist (vx, vy, wz)."""
        q, v = self.data.qpos[self._qpos], self.data.qvel[self._qvel]
        pose, twist = self._odometry()
        grip = self.robot.gripper['right'].current_action[1]
        return np.r_[q[:7], grip, q[7:], pose], np.r_[v[:7], self._grip_rate, v[7:], twist]

    def step(self, action, poses=None):
        if self.done:
            raise RuntimeError('episode is done')
        action = np.array(action, dtype=float)
        poses = dict(poses or {})
        for operation, active in self._active.items():  # a device with a goal takes the goal's step
            group = operation.partition('/')[0]
            if group == 'arm':
                poses['arm'] = self._command(group, active)
            else:
                action[7] = self._command(group, active)[0]
        gripper = self.robot.gripper['right']
        before = gripper.current_action[1]
        # The native gripper integrates a direction (+1 closes) by `speed` per step within
        # [-1, 1]; steer it toward the target while a native step gets strictly closer.
        error = action[7] - before
        after = np.clip(before + gripper.speed * np.sign(error), -1, 1)
        direction = float(np.sign(error)) if abs(action[7] - after) < abs(error) else 0.
        # In kitchens the native (legacy) base controller already takes body-frame velocity.
        base = action[9:12]
        if self.basic:
            parts = {'right': action[:7], 'torso': action[8:9]}
        elif self.hexa:
            # The arm's goal or hold gives OSC its input; always upstream's arm mode, in which the arm's goal is
            # where the hand is plus the delta, so a hold keeps the hand in the moving arm base.
            parts = {'right': self._goals.arm.command(), 'torso': self._torso(action[8]), 'base_mode': -1.}
        else:
            # Upstream's base mode while the base drives, as its demonstrations switch to it: the arm's goal then
            # updates from its previous goal, which keeps the hand there in the moving arm base.
            mode = 1. if np.any(base) else -1.
            parts = {'right': self._arm(poses.get('arm'), mode > 0), 'torso': self._torso(action[8]),
                     'base_mode': mode}
        self.env.step(self.robot.create_action_vector({**parts, 'right_gripper': [direction], 'base': base}))
        # Upstream's evaluation (robocasa/wrappers/gym_wrapper.py) evaluates the task again after the step's
        # state update and scores that, so predicates that count calls count twice per step, as there.
        self.success = bool(self.env._check_success())
        self.reward = float(self.success)
        self.env.sim.forward()
        self._grip_rate = (gripper.current_action[1] - before) / self.period
        self.steps += 1
        self.done = bool((self.max_steps and self.steps >= self.max_steps)
                         or (self.early_stop and self.success))
        if self.hexa:
            self._goals.stepped()
        for operation in list(self._active):
            self._follow(operation)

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
        return np.ascontiguousarray(self.env.sim.render(camera_name=camera, width=self.width,
                                                        height=self.height)[::-1])

    def render_depth(self, camera):
        from kinex_sim.core.mujoco_rendering import render_depth
        if camera not in self.cameras or self._depth is None:
            raise KeyError(camera)
        options = self.env.sim._render_context_offscreen.vopt
        self._depth.update_scene(self.data, camera=camera, scene_option=options)
        return render_depth(self._depth, self.model)

    def render_spectators(self):
        return self._spectator.capture()

    def spectator_intrinsics(self, name):
        return self._spectator.intrinsics(name)

    def close(self):
        for renderer in (self._spectator, self._depth):
            if renderer is not None:
                renderer.close()
        self._spectator = self._depth = None
        if self.env is not None:
            self.env.close()
            self.env = None
